"""Three-stage closed-form GTransNet SDE flow-map estimator and conditional rejection sampler.

Pipeline summary:
  1. Frozen two-hidden-layer multi-scale GTransNet representation (Cheng, Ju, Qiao, & Zhang, 2026):
       h_1(u) = tanh(gamma * (u A + R r)),
       psi_2(u) = sqrt(2 / N_2) * tanh(h_1(u) W_2),   |psi_{2,j}(u)| <= sqrt(2 / N_2).
  2. Three closed-form 5-fold trajectory-block MSE ridge regressions:
       Stage 1 (conditional drift):      phi_mu(x) = [1, u, psi_2(u)]      -> dY
       Stage 2 (conditional variance):   phi_v(x)  = [1, u, u^2, psi_2(u)] -> (dY - mu_hat(x))^2
       Stage 3 (conditional law of z):   phi_p(x)  = [1, psi_2(u)]         -> psi_Z(z)
  3. Exact state-dependent conditional sampling from the empirical standardized residual bank via
     a global state-independent upper envelope and O(1) Walker-Alias rejection sampling on GPU.
"""
from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable, Iterator, Sequence

import numpy as np
import torch

DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_GAMMAS = (0.5, 1.0, 2.0, 4.0)
DEFAULT_DELTA = 0.5

_CACHE_DIR = Path(__file__).resolve().parent / ".cache"
_alias_c_fn = None


def _load_optional_alias_c():
    """Compile a small optional C shared library (if gcc/clang is present) for fast O(N) alias setup."""
    global _alias_c_fn
    if _alias_c_fn is not None:
        return _alias_c_fn if _alias_c_fn is not False else None

    ext = ".dll" if hasattr(ct, "WinDLL") else ".so"
    export = "__declspec(dllexport) " if hasattr(ct, "WinDLL") else ""
    lib_path = _CACHE_DIR / f"walker_alias{ext}"
    c_path = _CACHE_DIR / "walker_alias.c"
    c_src = f"""
#include <stdint.h>
#include <stdlib.h>

{export}int build_alias_c(const double* prob, int64_t n, double* q_out, int32_t* alt_out) {{
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) sum += prob[i];
    if (!(sum > 0.0)) return -1;
    double scale = (double)n / sum;
    int64_t* small = (int64_t*)malloc((size_t)n * sizeof(int64_t));
    int64_t* big   = (int64_t*)malloc((size_t)n * sizeof(int64_t));
    if (!small || !big) {{ free(small); free(big); return -2; }}
    int64_t ns = 0, nb = 0;
    for (int64_t i = 0; i < n; i++) {{
        double w = prob[i] * scale;
        q_out[i] = w;
        alt_out[i] = (int32_t)i;
        if (w < 1.0) small[ns++] = i;
        else big[nb++] = i;
    }}
    while (ns > 0 && nb > 0) {{
        int64_t i = small[--ns];
        int64_t j = big[nb - 1];
        alt_out[i] = (int32_t)j;
        q_out[j] -= (1.0 - q_out[i]);
        if (q_out[j] < 1.0) small[ns++] = big[--nb];
    }}
    while (ns > 0) q_out[small[--ns]] = 1.0;
    while (nb > 0) q_out[big[--nb]] = 1.0;
    free(small);
    free(big);
    return 0;
}}
"""
    if not lib_path.exists():
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            _alias_c_fn = False
            return None
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        c_path.write_text(c_src, encoding="utf-8")
        cmd = [cc, "-O3", "-shared", str(c_path), "-o", str(lib_path)]
        if ext == ".so":
            cmd.insert(2, "-fPIC")
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            _alias_c_fn = False
            return None
    try:
        lib = ct.CDLL(str(lib_path))
        lib.build_alias_c.argtypes = [
            ct.POINTER(ct.c_double), ct.c_int64, ct.POINTER(ct.c_double), ct.POINTER(ct.c_int32)
        ]
        lib.build_alias_c.restype = ct.c_int
        _alias_c_fn = lib.build_alias_c
        return _alias_c_fn
    except Exception:
        _alias_c_fn = False
        return None


def build_alias(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact Walker's alias table (q, alt) for discrete weights proportional to `prob`."""
    prob = np.ascontiguousarray(prob, dtype=np.float64)
    n = len(prob)
    c_fn = _load_optional_alias_c()
    if c_fn is not None:
        q = np.empty(n, dtype=np.float64)
        alt = np.empty(n, dtype=np.int32)
        rc = c_fn(
            prob.ctypes.data_as(ct.POINTER(ct.c_double)),
            ct.c_int64(n),
            q.ctypes.data_as(ct.POINTER(ct.c_double)),
            alt.ctypes.data_as(ct.POINTER(ct.c_int32)),
        )
        assert rc == 0, f"Walker-Alias C builder failed with code {rc}"
        return q, alt

    total = float(prob.sum())
    assert total > 0.0 and math.isfinite(total)
    w = (prob * (n / total)).tolist()
    alt_list = list(range(n))
    small = [i for i, v in enumerate(w) if v < 1.0]
    big = [i for i, v in enumerate(w) if v >= 1.0]
    while small and big:
        i = small.pop()
        j = big[-1]
        alt_list[i] = j
        wj = w[j] - (1.0 - w[i])
        w[j] = wj
        if wj < 1.0:
            small.append(big.pop())
    for i in small:
        w[i] = 1.0
    for i in big:
        w[i] = 1.0
    return np.asarray(w, dtype=np.float64), np.asarray(alt_list, dtype=np.int32)


def make_gtransnet_weights(
    d: int,
    layer_widths: Sequence[int] = (1000, 200),
    r_proj: float = 1.0,
    gammas: float | Sequence[float] = DEFAULT_GAMMAS,
    delta: float = DEFAULT_DELTA,
    seed: int = 123,
) -> dict:
    """Initialize frozen multi-layer GTransNet parameters."""
    assert len(layer_widths) >= 1
    rng = np.random.default_rng(seed)
    n1 = int(layer_widths[0])

    # Layer 1: unit-sphere directions a_m in S^{d-1} and offsets r_m ~ U[-1, 1]
    z = rng.standard_normal((d, n1))
    norms = np.linalg.norm(z, axis=0, keepdims=True)
    A = np.ascontiguousarray(z / np.where(norms > 1e-15, norms, 1.0), dtype=np.float64)
    r = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=n1), dtype=np.float64)

    if isinstance(gammas, (int, float)):
        gamma_vec = np.full(n1, float(gammas), dtype=np.float64)
    else:
        g_list = [float(g) for g in gammas]
        gamma_vec = np.empty(n1, dtype=np.float64)
        k = len(g_list)
        for idx, gv in enumerate(g_list):
            gamma_vec[(idx * n1) // k : ((idx + 1) * n1) // k] = gv

    # Hidden layers l >= 2: zero bias, W_l ~ N(0, delta / N_{l-1})
    w_hidden = []
    for l_idx in range(1, len(layer_widths)):
        n_in = int(layer_widths[l_idx - 1])
        n_out = int(layer_widths[l_idx])
        sigma_l = math.sqrt(float(delta) / float(n_in))
        w_hidden.append(np.ascontiguousarray(rng.normal(0.0, sigma_l, size=(n_in, n_out)), dtype=np.float64))

    nf = int(layer_widths[-1])
    return {
        "d": d,
        "layer_widths": [int(w) for w in layer_widths],
        "nf": nf,
        "amp": math.sqrt(2.0 / float(nf)),
        "r_proj": float(r_proj),
        "gamma_vec": gamma_vec,
        "delta": float(delta),
        "A": A,
        "r": r,
        "W_hidden": w_hidden,
    }


def weights_to_gpu(net: dict, device: torch.device = DEVICE, dtype: torch.dtype = torch.float32) -> dict:
    """Transfer frozen GTransNet weights to `device`."""
    return {
        "A": torch.as_tensor(net["A"], device=device, dtype=dtype),
        "r_scaled": torch.as_tensor(net["r_proj"] * net["r"], device=device, dtype=dtype),
        "gamma": torch.as_tensor(net["gamma_vec"], device=device, dtype=dtype),
        "W_hidden": [torch.as_tensor(W, device=device, dtype=dtype) for W in net["W_hidden"]],
        "amp": float(net["amp"]),
        "nf": int(net["nf"]),
    }


@torch.inference_mode()
def eval_psi_gpu(u: torch.Tensor, net_gpu: dict, scaled: bool = True) -> torch.Tensor:
    """Evaluate final hidden-layer features psi_L(u) on GPU."""
    h = torch.tanh((u @ net_gpu["A"] + net_gpu["r_scaled"]) * net_gpu["gamma"])
    for Wl in net_gpu["W_hidden"]:
        h = torch.tanh(h @ Wl)
    return h * net_gpu["amp"] if scaled else h


def schur_kfold_cv(
    Gs: list[np.ndarray],
    Zs: list[np.ndarray],
    Y2s: list[np.ndarray],
    ns: list[int],
    pen_diag: np.ndarray,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact K-fold Gram RidgeCV over a finite penalty grid via Schur-complement eigendecomposition.

    Leaves intercept column 0 unpenalized (`pen_diag[0] == 0.0`) and scales positive diagonal
    penalties `pen_diag[1:] > 0` by candidate ridge parameter lambda in `grid`.
    """
    n_folds = len(Gs)
    n_tot = sum(ns)
    G_tot = sum(Gs)
    Z_tot = sum(Zs)
    p, d_y = Z_tot.shape

    assert pen_diag[0] == 0.0 and np.all(pen_diag[1:] > 0.0)
    d_inv_sqrt = 1.0 / np.sqrt(pen_diag[1:])
    lams = np.asarray(grid, dtype=np.float64)
    n_grid = len(lams)

    fold_losses = np.empty((n_grid, n_folds, d_y), dtype=np.float64)
    for k in range(n_folds):
        ntr = float(n_tot - ns[k])
        G_tr = (G_tot - Gs[k]) / ntr
        Z_tr = (Z_tot - Zs[k]) / ntr

        g00 = float(G_tr[0, 0])
        c = G_tr[1:, 0]
        z0 = Z_tr[0]
        S = G_tr[1:, 1:] - np.outer(c, c) / g00
        Z_eff = Z_tr[1:] - np.outer(c, z0) / g00

        M = (S * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
        eig, Q = np.linalg.eigh(0.5 * (M + M.T))
        eig = np.maximum(eig, 0.0)

        A_proj = Q.T @ (d_inv_sqrt[:, None] * Z_eff)
        DQ = d_inv_sqrt[:, None] * Q

        Gk, Zk, Y2k = Gs[k], Zs[k], Y2s[k]
        nk = float(ns[k])
        W = np.empty((p, d_y), dtype=np.float64)
        for ci in range(n_grid):
            W1 = DQ @ (A_proj / (eig[:, None] + lams[ci]))
            W[0] = (z0 - c @ W1) / g00
            W[1:] = W1
            GW = Gk @ W
            fold_losses[ci, k] = (Y2k - 2.0 * np.sum(Zk * W, axis=0) + np.sum(W * GW, axis=0)) / nk

    fold_w = np.asarray(ns, dtype=np.float64) / float(n_tot)
    mean_L = np.tensordot(fold_w, fold_losses, axes=([0], [1]))

    G_all = G_tot / float(n_tot)
    Z_all = Z_tot / float(n_tot)
    P_mat = np.diag(pen_diag)

    best_idx = np.argmin(mean_L, axis=0)
    best_lams = lams[best_idx]
    W_final = np.empty((p, d_y), dtype=np.float64)
    for idx_u in set(int(i) for i in best_idx):
        cols = [r for r, idx_r in enumerate(best_idx) if int(idx_r) == idx_u]
        W_final[:, cols] = np.linalg.solve(G_all + lams[idx_u] * P_mat, Z_all[:, cols])

    return W_final, best_lams, mean_L


def compute_woodbury_stage3(G_p_mean: np.ndarray, lp: float) -> dict:
    """Schur-complement + low-rank Woodbury representation of `(G_p_mean + lp * diag(0, I))^{-1}`."""
    g00 = float(G_p_mean[0, 0])
    c = G_p_mean[1:, 0].copy()
    S = G_p_mean[1:, 1:] - np.outer(c, c) / g00
    eig, V = np.linalg.eigh(0.5 * (S + S.T))
    eig = np.maximum(eig, 0.0)

    keep = eig > (1e-12 * lp)
    eig_k = eig[keep]
    V_k = np.ascontiguousarray(V[:, keep], dtype=np.float64)
    w_k = eig_k / (lp * (eig_k + lp))
    return {
        "g00": g00,
        "c": c,
        "lp": float(lp),
        "V_k": V_k,
        "w_k": w_k,
    }


@torch.inference_mode()
def compute_q_x_gpu(psi_scaled: torch.Tensor, wb_gpu: dict, n_bank: int) -> torch.Tensor:
    """Evaluate `q(x) = (1 / n_bank) * [1, psi_scaled] @ G_{p,lambda}^{-1}` via Woodbury formula."""
    B, nf = psi_scaled.shape
    c = wb_gpu["c"]
    lp = wb_gpu["lp"]
    V_k = wb_gpu["V_k"]
    w_k = wb_gpu["w_k"]
    g00 = wb_gpu["g00"]

    delta = psi_scaled - c[None, :]
    if V_k.shape[1] > 0:
        proj = (delta @ V_k) * w_k[None, :]
        q1 = (delta * (1.0 / lp)) - (proj @ V_k.T)
    else:
        q1 = delta * (1.0 / lp)

    q0 = (1.0 - (q1 @ c)) / g00
    q_all = torch.empty((B, 1 + nf), device=psi_scaled.device, dtype=DTYPE)
    q_all[:, 0] = q0
    q_all[:, 1:] = q1
    q_all *= 1.0 / float(n_bank)
    return q_all


@torch.inference_mode()
def fit_flowmap(
    block_iter_fn: Callable[[int], Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    d: int,
    n_obs: int,
    layer_widths: Sequence[int] = (1000, 200),
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    delta: float = DEFAULT_DELTA,
    seed: int = 123,
    pen_poly: float = 1e-5,
    chunk_sz: int = 131_072,
    device: torch.device = DEVICE,
) -> tuple[dict, dict]:
    """Fit the 3-stage GTransNet SDE flow-map and construct the Walker-Alias residual bank."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    grid_12 = np.logspace(-9, 3, 49)
    grid_3 = np.logspace(math.log10(0.005), math.log10(2.0), 15)

    # Pass 0: Empirical state standardization (m, s) and unit-direction projection radius R_proj
    sum_x = torch.zeros(d, device=device, dtype=DTYPE)
    sum_x2 = torch.zeros(d, device=device, dtype=DTYPE)
    n_cal = 0
    x_samp = None
    for X_blk, _, _ in block_iter_fn(min(n_obs, 4_000_000)):
        sum_x += X_blk.sum(dim=0)
        sum_x2 += (X_blk * X_blk).sum(dim=0)
        n_cal += len(X_blk)
        if x_samp is None:
            x_samp = X_blk[:4096].cpu().numpy()
    m = (sum_x / n_cal).cpu().numpy()
    var_x = np.maximum((sum_x2 / n_cal).cpu().numpy() - m * m, 0.0)
    s = np.where(np.sqrt(var_x) > 1e-14, np.sqrt(var_x), 1.0)

    u_samp = (x_samp - m) / s
    rng_r = np.random.default_rng(seed + 17)
    Z_r = rng_r.standard_normal((d, 256))
    Z_r /= np.maximum(np.linalg.norm(Z_r, axis=0, keepdims=True), 1e-15)
    r_proj = max(float(np.quantile(np.abs(u_samp @ Z_r), 0.99)), 1.0)

    net = make_gtransnet_weights(d, layer_widths, r_proj=r_proj, gammas=gammas, delta=delta, seed=seed)
    nf = int(net["nf"])
    amp = float(net["amp"])
    p_full = 1 + 2 * d + nf

    m_t = torch.as_tensor(m, device=device, dtype=DTYPE)
    invs_t = torch.as_tensor(1.0 / s, device=device, dtype=DTYPE)
    net_f32 = weights_to_gpu(net, device=device, dtype=torch.float32)

    def eval_F_chunk(xc: torch.Tensor) -> torch.Tensor:
        u = (xc - m_t) * invs_t
        psi = eval_psi_gpu(u.to(torch.float32), net_f32, scaled=True).to(DTYPE)
        F = torch.empty((len(xc), p_full), device=device, dtype=DTYPE)
        F[:, 0] = 1.0
        F[:, 1 : 1 + d] = u
        F[:, 1 + d : 1 + 2 * d] = u * u
        F[:, 1 + 2 * d :] = psi
        return F

    # Pass 1: 5-fold Gram matrices and Stage-1 drift targets over all n_obs pairs
    Gs_t = [torch.zeros((p_full, p_full), device=device, dtype=DTYPE) for _ in range(5)]
    Z1_t = [torch.zeros((p_full, d), device=device, dtype=DTYPE) for _ in range(5)]
    Y1_2t = [torch.zeros(d, device=device, dtype=DTYPE) for _ in range(5)]
    ns = [0] * 5

    for X_blk, Y_blk, f_blk in block_iter_fn(n_obs):
        nb = len(X_blk)
        f_min = int(f_blk[0].item())
        f_same = bool((f_blk == f_min).all().item())
        for st in range(0, nb, chunk_sz):
            sl = slice(st, min(st + chunk_sz, nb))
            xc, yc = X_blk[sl], Y_blk[sl]
            F = eval_F_chunk(xc)
            if f_same:
                Gs_t[f_min].addmm_(F.T, F)
                Z1_t[f_min].addmm_(F.T, yc)
                Y1_2t[f_min] += (yc * yc).sum(dim=0)
                ns[f_min] += len(xc)
            else:
                fc = f_blk[sl]
                for k in range(5):
                    mk = fc == k
                    cnt = int(mk.sum().item())
                    if cnt:
                        Fk, yk = F[mk], yc[mk]
                        Gs_t[k].addmm_(Fk.T, Fk)
                        Z1_t[k].addmm_(Fk.T, yk)
                        Y1_2t[k] += (yk * yk).sum(dim=0)
                        ns[k] += cnt

    assert sum(ns) == n_obs, f"Expected {n_obs} pairs, observed {sum(ns)}"
    Gs_np = [g.cpu().numpy() for g in Gs_t]
    Z1_np = [z.cpu().numpy() for z in Z1_t]
    Y1_2np = [y.cpu().numpy() for y in Y1_2t]
    del Gs_t, Z1_t, Y1_2t

    idx_mu = np.r_[0, np.arange(1, 1 + d), np.arange(1 + 2 * d, p_full)]
    pen_mu = np.r_[0.0, np.full(d, pen_poly), np.ones(nf)]
    W_mu_sub, lam_m, _ = schur_kfold_cv(
        [G[np.ix_(idx_mu, idx_mu)] for G in Gs_np],
        [Z[idx_mu] for Z in Z1_np],
        Y1_2np,
        ns,
        pen_mu,
        grid_12,
    )
    W_mu_full = np.zeros((p_full, d), dtype=np.float64)
    W_mu_full[idx_mu] = W_mu_sub
    W_mu_t = torch.as_tensor(W_mu_full, device=device, dtype=DTYPE)

    # Pass 2: Stage-2 conditional variance targets e^2 = (dY - mu_hat(X))^2
    Z2_t = [torch.zeros((p_full, d), device=device, dtype=DTYPE) for _ in range(5)]
    Y2_2t = [torch.zeros(d, device=device, dtype=DTYPE) for _ in range(5)]
    for X_blk, Y_blk, f_blk in block_iter_fn(n_obs):
        nb = len(X_blk)
        f_min = int(f_blk[0].item())
        f_same = bool((f_blk == f_min).all().item())
        for st in range(0, nb, chunk_sz):
            sl = slice(st, min(st + chunk_sz, nb))
            xc, yc = X_blk[sl], Y_blk[sl]
            F = eval_F_chunk(xc)
            e2 = (yc - F @ W_mu_t) ** 2
            if f_same:
                Z2_t[f_min].addmm_(F.T, e2)
                Y2_2t[f_min] += (e2 * e2).sum(dim=0)
            else:
                fc = f_blk[sl]
                for k in range(5):
                    mk = fc == k
                    if bool(mk.any()):
                        Fk, ek2 = F[mk], e2[mk]
                        Z2_t[k].addmm_(Fk.T, ek2)
                        Y2_2t[k] += (ek2 * ek2).sum(dim=0)

    pen_v = np.r_[0.0, np.full(2 * d, pen_poly), np.ones(nf)]
    W_v, lam_v, _ = schur_kfold_cv(
        Gs_np,
        [z.cpu().numpy() for z in Z2_t],
        [y.cpu().numpy() for y in Y2_2t],
        ns,
        pen_v,
        grid_12,
    )
    W_v_t = torch.as_tensor(W_v, device=device, dtype=DTYPE)
    del Z2_t, Y2_2t

    # Pass 3: Stage-3 conditional characteristic-feature RidgeCV + empirical residual bank
    mz = 64
    rng_z = np.random.default_rng(777)
    Az_np = np.ascontiguousarray(rng_z.standard_normal((d, mz)), dtype=np.float64)
    bz_np = np.ascontiguousarray(rng_z.uniform(0.0, 2.0 * math.pi, size=mz), dtype=np.float64)
    Az_t = torch.as_tensor(Az_np / math.sqrt(max(d, 1)), device=device, dtype=DTYPE)
    bz_t = torch.as_tensor(bz_np, device=device, dtype=DTYPE)
    amp_z = math.sqrt(2.0 / mz)

    idx_p = np.r_[0, np.arange(1 + 2 * d, p_full)]
    p_p = 1 + nf
    Gs_p_np = [G[np.ix_(idx_p, idx_p)] for G in Gs_np]
    Z3_t = [torch.zeros((p_p, mz), device=device, dtype=DTYPE) for _ in range(5)]
    Y3_2t = [torch.zeros(mz, device=device, dtype=DTYPE) for _ in range(5)]

    max_bank_rows = min(4_000_000, max(250_000, int((3.0 * (1024 ** 3)) // (nf * 4))))
    use_all_bank = n_obs <= max_bank_rows
    stride = 1 if use_all_bank else max(1, n_obs // max_bank_rows)
    n_cap = n_obs if use_all_bank else (n_obs + stride - 1) // stride

    z_bank = np.empty((n_cap, d), dtype=np.float64)
    psi_cache_f32 = np.empty((n_cap, nf), dtype=np.float32)
    neg_var_cnt = 0
    written = 0
    seen = 0

    for X_blk, Y_blk, f_blk in block_iter_fn(n_obs):
        nb = len(X_blk)
        f_min = int(f_blk[0].item())
        f_same = bool((f_blk == f_min).all().item())
        for st in range(0, nb, chunk_sz):
            sl = slice(st, min(st + chunk_sz, nb))
            xc, yc = X_blk[sl], Y_blk[sl]
            F = eval_F_chunk(xc)
            e = yc - F @ W_mu_t
            vp = F @ W_v_t
            neg_var_cnt += int((vp <= 0.0).sum().item())
            sc = torch.sqrt(torch.clamp(vp, min=0.0))
            z = torch.where(sc > 0.0, e / sc.clamp_min(1e-300), torch.zeros_like(e))

            psi_z = torch.cos(z @ Az_t + bz_t) * amp_z
            Fp = torch.empty((len(xc), p_p), device=device, dtype=DTYPE)
            Fp[:, 0] = 1.0
            Fp[:, 1:] = F[:, 1 + 2 * d :]

            if f_same:
                Z3_t[f_min].addmm_(Fp.T, psi_z)
                Y3_2t[f_min] += (psi_z * psi_z).sum(dim=0)
            else:
                fc = f_blk[sl]
                for k in range(5):
                    mk = fc == k
                    if bool(mk.any()):
                        Fpk, pzk = Fp[mk], psi_z[mk]
                        Z3_t[k].addmm_(Fpk.T, pzk)
                        Y3_2t[k] += (pzk * pzk).sum(dim=0)

            c_len = len(xc)
            if use_all_bank:
                z_sub = z
                psi_sub = F[:, 1 + 2 * d :]
            else:
                off = (stride - (seen % stride)) % stride
                if off < c_len:
                    z_sub = z[off::stride]
                    psi_sub = F[off::stride, 1 + 2 * d :]
                else:
                    z_sub = None
            seen += c_len
            if z_sub is not None and len(z_sub) > 0:
                ew = written + len(z_sub)
                z_bank[written:ew] = z_sub.cpu().numpy()
                psi_cache_f32[written:ew] = psi_sub.to(torch.float32).cpu().numpy()
                written = ew

    pen_p = np.r_[0.0, np.ones(nf)]
    _, _, mean_L3 = schur_kfold_cv(
        Gs_p_np,
        [z.cpu().numpy() for z in Z3_t],
        [y.cpu().numpy() for y in Y3_2t],
        ns,
        pen_p,
        grid_3,
    )
    del Z3_t, Y3_2t
    best_lp = float(grid_3[int(np.argmin(mean_L3.sum(axis=1)))])

    G_p_all = sum(Gs_p_np) / float(n_obs)
    wb = compute_woodbury_stage3(G_p_all, best_lp)
    wb_gpu = {
        "g00": wb["g00"],
        "lp": wb["lp"],
        "c": torch.as_tensor(wb["c"], device=device, dtype=DTYPE),
        "V_k": torch.as_tensor(wb["V_k"], device=device, dtype=DTYPE),
        "w_k": torch.as_tensor(wb["w_k"], device=device, dtype=DTYPE),
    }

    z_bank = z_bank[:written]
    psi_cache_f32 = psi_cache_f32[:written]
    envelopes = np.empty(written, dtype=np.float64)
    for st in range(0, written, chunk_sz):
        sl = slice(st, min(st + chunk_sz, written))
        psi_b = torch.as_tensor(psi_cache_f32[sl], device=device, dtype=DTYPE)
        B_b = compute_q_x_gpu(psi_b, wb_gpu, n_bank=1)
        env_c = (B_b[:, 0].abs() + amp * B_b[:, 1:].abs().sum(dim=1)) * (1.0 + 1e-5)
        envelopes[sl] = env_c.cpu().numpy()
    envelopes /= float(written)
    alias_q, alias_i = build_alias(envelopes)

    fit_s = time.perf_counter() - t0
    model = {
        "d": d,
        "nf": nf,
        "p": p_full,
        "amp": amp,
        "m": m,
        "s": s,
        "net": net,
        "mu": W_mu_full,
        "v": W_v,
        "lam_m": [float(v) for v in lam_m],
        "lam_v": [float(v) for v in lam_v],
        "lam_p": best_lp,
        "wb": wb,
        "n_train": n_obs,
        "fit_total_s": fit_s,
    }
    bank = {
        "n_bank": written,
        "z_bank": z_bank,
        "psi_cache_f32": psi_cache_f32,
        "envelopes": envelopes,
        "alias_q": alias_q,
        "alias_i": alias_i,
        "envelope_sum": float(envelopes.sum()),
        "neg_var_frac": float(neg_var_cnt / max(n_obs * d, 1)),
    }
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, bank


@torch.inference_mode()
def evaluate_conditional(
    model: dict,
    bank: dict,
    states_eval: np.ndarray,
    probe: np.ndarray,
    chunk_bank: int = 131_072,
    device: torch.device = DEVICE,
) -> dict:
    """Evaluate exact effective drift/diffusion on `states_eval` and one-step conditional law at `probe`."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    d = int(model["d"])
    nf = int(model["nf"])
    p_full = 1 + 2 * d + nf

    states_eval = np.asarray(states_eval, dtype=np.float64).reshape(-1, d)
    probe = np.asarray(probe, dtype=np.float64).reshape(1, d)
    combined = np.vstack([states_eval, probe])
    n_st = len(states_eval)
    n_comb = len(combined)

    m_t = torch.as_tensor(model["m"], device=device, dtype=DTYPE)
    invs_t = torch.as_tensor(1.0 / model["s"], device=device, dtype=DTYPE)
    net_f32 = weights_to_gpu(model["net"], device=device, dtype=torch.float32)
    W_mu_t = torch.as_tensor(model["mu"], device=device, dtype=DTYPE)
    W_v_t = torch.as_tensor(model["v"], device=device, dtype=DTYPE)

    u = (torch.as_tensor(combined, device=device, dtype=DTYPE) - m_t) * invs_t
    psi_c = eval_psi_gpu(u.to(torch.float32), net_f32, scaled=True).to(DTYPE)
    F_comb = torch.empty((n_comb, p_full), device=device, dtype=DTYPE)
    F_comb[:, 0] = 1.0
    F_comb[:, 1 : 1 + d] = u
    F_comb[:, 1 + d : 1 + 2 * d] = u * u
    F_comb[:, 1 + 2 * d :] = psi_c

    mu_comb = (F_comb @ W_mu_t).cpu().numpy()
    sc_comb = torch.sqrt(torch.clamp(F_comb @ W_v_t, min=0.0)).cpu().numpy()

    n_bank = int(bank["n_bank"])
    z_bank = bank["z_bank"]
    psi_cache = bank["psi_cache_f32"]

    wb = model["wb"]
    wb_gpu = {
        "g00": wb["g00"],
        "lp": wb["lp"],
        "c": torch.as_tensor(wb["c"], device=device, dtype=DTYPE),
        "V_k": torch.as_tensor(wb["V_k"], device=device, dtype=DTYPE),
        "w_k": torch.as_tensor(wb["w_k"], device=device, dtype=DTYPE),
    }
    Q_comb = compute_q_x_gpu(psi_c, wb_gpu, n_bank=n_bank)

    sum_pos = torch.zeros(n_comb, device=device, dtype=DTYPE)
    sum_wz = torch.zeros((n_comb, d), device=device, dtype=DTYPE)
    sum_wz2 = torch.zeros((n_comb, d), device=device, dtype=DTYPE)
    probe_weights = np.empty(n_bank, dtype=np.float64)

    for st in range(0, n_bank, chunk_bank):
        sl = slice(st, min(st + chunk_bank, n_bank))
        zb = torch.as_tensor(z_bank[sl], device=device, dtype=DTYPE)
        psib = torch.as_tensor(psi_cache[sl], device=device, dtype=DTYPE)
        Fp_b = torch.empty((len(zb), 1 + nf), device=device, dtype=DTYPE)
        Fp_b[:, 0] = 1.0
        Fp_b[:, 1:] = psib

        Wp = torch.clamp(Q_comb @ Fp_b.T, min=0.0)
        sum_pos += Wp.sum(dim=1)
        sum_wz.addmm_(Wp, zb)
        sum_wz2.addmm_(Wp, zb * zb)
        probe_weights[sl] = Wp[-1].cpu().numpy()

    sp_np = np.maximum(sum_pos[:n_st].cpu().numpy()[:, None], 1e-300)
    ez_states = sum_wz[:n_st].cpu().numpy() / sp_np
    ez2_states = sum_wz2[:n_st].cpu().numpy() / sp_np
    inc_mean = mu_comb[:n_st] + sc_comb[:n_st] * ez_states
    inc_std = sc_comb[:n_st] * np.sqrt(np.maximum(ez2_states - ez_states * ez_states, 0.0))
    probe_weights /= max(probe_weights.sum(), 1e-300)

    probe_atoms = probe[0] + mu_comb[-1] + sc_comb[-1] * z_bank
    probe_mean = probe_weights @ probe_atoms
    diff_p = probe_atoms - probe_mean[None, :]
    probe_cov = (diff_p * probe_weights[:, None]).T @ diff_p

    return {
        "inc_mean": inc_mean,
        "inc_std": inc_std,
        "probe_atoms": probe_atoms,
        "probe_weights": probe_weights,
        "probe_mean": probe_mean,
        "probe_cov": probe_cov,
    }


def compute_1d_wasserstein1(
    pdf_x: np.ndarray,
    pdf_ref: np.ndarray,
    probe_atoms: np.ndarray,
    probe_weights: np.ndarray,
) -> float:
    """Compute 1D Wasserstein-1 distance between discrete conditional law and reference PDF."""
    cdf_r = np.cumsum(pdf_ref)
    cdf_r = cdf_r / cdf_r[-1]
    u_q = (np.arange(32768, dtype=np.float64) + 0.5) / 32768.0
    q_ref = pdf_x[np.minimum(np.searchsorted(cdf_r, u_q), len(pdf_x) - 1)]

    atoms = probe_atoms[:, 0]
    order = np.argsort(atoms)
    atoms_sorted = atoms[order]
    cdf_m = np.cumsum(probe_weights[order])
    cdf_m[-1] = 1.0
    q_mod = atoms_sorted[np.minimum(np.searchsorted(cdf_m, u_q), len(atoms_sorted) - 1)]
    return float(np.mean(np.abs(q_mod - q_ref)))


@torch.inference_mode()
def rollout_flowmap(
    model: dict,
    bank: dict,
    x0: np.ndarray,
    steps: int,
    seed: int,
    limit: float = 1e6,
    record_single_path: bool = False,
    path_batch: int = 50_000,
    device: torch.device = DEVICE,
) -> dict:
    """Autonomous multi-step GPU rollout via exact Walker-Alias conditional rejection sampling."""
    t0 = time.perf_counter()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        d = int(model["d"])
        x0 = np.ascontiguousarray(x0, dtype=np.float64)
        n_paths = len(x0)

        m_t = torch.as_tensor(model["m"], device=device, dtype=DTYPE)
        invs_t = torch.as_tensor(1.0 / model["s"], device=device, dtype=DTYPE)
        net_f32 = weights_to_gpu(model["net"], device=device, dtype=torch.float32)
        W_mu_t = torch.as_tensor(model["mu"], device=device, dtype=DTYPE)
        W_v_t = torch.as_tensor(model["v"], device=device, dtype=DTYPE)

        z_bank_t = torch.as_tensor(bank["z_bank"], device=device, dtype=DTYPE)
        psi_cache_t = torch.as_tensor(bank["psi_cache_f32"], device=device, dtype=torch.float32)
        env_t = torch.as_tensor(bank["envelopes"], device=device, dtype=DTYPE)
        al_q_t = torch.as_tensor(bank["alias_q"], device=device, dtype=DTYPE)
        al_i_t = torch.as_tensor(bank["alias_i"], device=device, dtype=torch.int64)
        n_bank = int(bank["n_bank"])

        wb = model["wb"]
        wb_gpu = {
            "g00": wb["g00"],
            "lp": wb["lp"],
            "c": torch.as_tensor(wb["c"], device=device, dtype=DTYPE),
            "V_k": torch.as_tensor(wb["V_k"], device=device, dtype=DTYPE),
            "w_k": torch.as_tensor(wb["w_k"], device=device, dtype=DTYPE),
        }

        state = torch.as_tensor(x0, device=device, dtype=DTYPE).clone()
        ever_neg = torch.zeros(n_paths, device=device, dtype=torch.int32)

        mean_trace_t = torch.empty((steps + 1, d), device=device, dtype=DTYPE)
        std_trace_t = torch.empty((steps + 1, d), device=device, dtype=DTYPE)
        cnt_trace_t = torch.full((steps + 1,), n_paths, device=device, dtype=torch.int64)
        mean_trace_t[0] = state.mean(dim=0)
        std_trace_t[0] = torch.sqrt(torch.clamp((state * state).mean(dim=0) - mean_trace_t[0] ** 2, min=0.0))
        fixed = np.ptp(x0, axis=0) == 0
        if np.any(fixed):
            f_mask = torch.as_tensor(fixed, device=device)
            mean_trace_t[0, f_mask] = state[0, f_mask]
            std_trace_t[0, f_mask] = 0.0

        sample_traj_t = torch.empty((steps + 1, d), device=device, dtype=DTYPE) if record_single_path else None
        if sample_traj_t is not None:
            sample_traj_t[0] = state[0]

        rng = torch.Generator(device=device).manual_seed(int(seed))
        props_gpu = torch.zeros((), device=device, dtype=torch.int64)
        acc_gpu = torch.zeros((), device=device, dtype=torch.int64)

        for step_idx in range(steps):
            for b0 in range(0, n_paths, path_batch):
                b1 = min(b0 + path_batch, n_paths)
                cur_x = state[b0:b1]
                bs = b1 - b0

                u = (cur_x - m_t) * invs_t
                psi_val = eval_psi_gpu(u.to(torch.float32), net_f32, scaled=True).to(DTYPE)

                mu_val = W_mu_t[0:1] + u @ W_mu_t[1 : 1 + d] + psi_val @ W_mu_t[1 + 2 * d :]
                v_val = (
                    W_v_t[0:1]
                    + u @ W_v_t[1 : 1 + d]
                    + (u * u) @ W_v_t[1 + d : 1 + 2 * d]
                    + psi_val @ W_v_t[1 + 2 * d :]
                )
                sc_val = torch.sqrt(torch.clamp(v_val, min=0.0))

                q_x = compute_q_x_gpu(psi_val, wb_gpu, n_bank=n_bank)
                q_x_f32 = q_x[:, 1:].to(torch.float32)
                q_x0_f64 = q_x[:, 0]

                first_ntry = 8 if bs > 4096 else (16 if bs > 256 else 48)
                col_j = torch.randint(n_bank, (bs, first_ntry), device=device, generator=rng)
                u_al = torch.rand((bs, first_ntry), device=device, dtype=DTYPE, generator=rng)
                cand = torch.where(u_al < al_q_t[col_j], col_j, al_i_t[col_j])
                dot_val = torch.bmm(psi_cache_t[cand], q_x_f32.unsqueeze(-1)).squeeze(-1).to(DTYPE)
                val = q_x0_f64[:, None] + dot_val
                u_ac = torch.rand((bs, first_ntry), device=device, dtype=DTYPE, generator=rng)
                ok = val > env_t[cand] * u_ac
                found, first = ok.to(torch.int32).max(1)

                props_gpu += torch.where(found > 0, first + 1, torch.full_like(first, first_ntry)).sum()
                n_found = int(found.sum().item())
                acc_gpu += n_found

                if n_found == bs:
                    chosen = cand.gather(1, first[:, None]).squeeze(1)
                else:
                    chosen = torch.empty(bs, device=device, dtype=torch.int64)
                    acc_mask = found > 0
                    chosen[acc_mask] = cand[acc_mask].gather(1, first[acc_mask, None]).squeeze(1)
                    rem = torch.nonzero(~acc_mask, as_tuple=False).squeeze(1)
                    for _ in range(8192):
                        n_rem = int(rem.numel())
                        if n_rem == 0:
                            break
                        ntry = 8 if n_rem > 4096 else (16 if n_rem > 256 else 48)
                        cj = torch.randint(n_bank, (n_rem, ntry), device=device, generator=rng)
                        ua = torch.rand((n_rem, ntry), device=device, dtype=DTYPE, generator=rng)
                        cd = torch.where(ua < al_q_t[cj], cj, al_i_t[cj])
                        dv = torch.bmm(psi_cache_t[cd], q_x_f32[rem].unsqueeze(-1)).squeeze(-1).to(DTYPE)
                        vl = q_x0_f64[rem, None] + dv
                        uac = torch.rand((n_rem, ntry), device=device, dtype=DTYPE, generator=rng)
                        ok2 = vl > env_t[cd] * uac
                        fd2, fs2 = ok2.to(torch.int32).max(1)
                        props_gpu += torch.where(fd2 > 0, fs2 + 1, torch.full_like(fs2, ntry)).sum()
                        acc_gpu += fd2.sum()
                        am2 = fd2 > 0
                        if bool(am2.any()):
                            chosen[rem[am2]] = cd[am2].gather(1, fs2[am2, None]).squeeze(1)
                        rem = rem[~am2]
                    if int(rem.numel()) > 0:
                        raise RuntimeError(f"Conditional rejection exceeded retry budget on {int(rem.numel())} paths")

                nxt = cur_x + mu_val + sc_val * z_bank_t[chosen]
                state[b0:b1] = nxt
                if d == 1:
                    ever_neg[b0:b1] |= (nxt[:, 0] < 0.0).to(torch.int32)

            mm = state.mean(dim=0)
            m2 = (state * state).mean(dim=0)
            mean_trace_t[step_idx + 1] = mm
            std_trace_t[step_idx + 1] = torch.sqrt(torch.clamp(m2 - mm * mm, min=0.0))
            if sample_traj_t is not None:
                sample_traj_t[step_idx + 1] = state[0]

        ok_end = torch.isfinite(state).all(dim=1) & (state.abs() < limit).all(dim=1)
        if not bool(ok_end.all()):
            n_ok = int(ok_end.sum().item())
            cnt_trace_t[-1] = n_ok
            if n_ok > 0:
                v_st = state[ok_end]
                mm = v_st.mean(dim=0)
                mean_trace_t[-1] = mm
                std_trace_t[-1] = torch.sqrt(torch.clamp((v_st * v_st).mean(dim=0) - mm * mm, min=0.0))

        mean_trace = mean_trace_t.cpu().numpy()
        std_trace = std_trace_t.cpu().numpy()
        cnt_trace = cnt_trace_t.cpu().numpy()
        end_phys = state.cpu().numpy()
        sample_traj = sample_traj_t.cpu().numpy() if sample_traj_t is not None else None
        neg_paths = int(ever_neg.sum().item())
        total_acc = int(acc_gpu.item())
        total_props = int(props_gpu.item())
        elapsed = time.perf_counter() - t0
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.cuda.empty_cache()

    return {
        "m": mean_trace,
        "s": std_trace,
        "count": cnt_trace,
        "end": end_phys,
        "sample_traj": sample_traj,
        "negative_paths": neg_paths,
        "acceptance_rate": float(total_acc / max(total_props, 1)),
        "elapsed_s": elapsed,
    }
