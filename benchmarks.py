"""Benchmark definitions, streaming trajectory generators, and ground-truth references.

Implements all 10 stochastic dynamical system benchmarks (14 experiments total) from Section 4 of:
  Liu, Chen, Xiu, & Zhang (2024), "A Training-Free Conditional Diffusion Model for Learning
  Stochastic Dynamical Systems", arXiv:2410.03108v1.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REF_DIR = HERE / "reference_data"

DTYPE = torch.float64

BENCHMARK_ORDER = [
    "ou", "gbm", "nonlinear", "trig", "well", "exp", "log",
    "ou2", "osc",
    "ou5_r1", "ou5_r2", "ou5_r3", "ou5_r4", "ou5_r5",
]

# Published baseline metrics from Liu, Chen, Xiu, & Zhang (arXiv:2410.03108v1, Tables 1 & 2, p. 23)
PUBLISHED_BASELINES = {
    "ou":        {"gan_Ea": 3.7615e-2, "liu_Ea": 2.0264e-2, "gan_Eb": 3.4912e-3, "liu_Eb": 2.5218e-3,
                  "gan_Em": 1.3538e-3, "liu_Em": 3.6823e-3, "gan_Es": 7.3188e-4, "liu_Es": 5.4972e-4},
    "gbm":       {"gan_Ea": 3.8360e-2, "liu_Ea": 1.3084e-2, "gan_Eb": 3.0818e-2, "liu_Eb": 2.1089e-2,
                  "gan_Em": 1.0389e-1, "liu_Em": 3.1599e-2, "gan_Es": 2.3274e-1, "liu_Es": 8.9173e-2},
    "nonlinear": {"gan_Ea": 2.9407e-2, "liu_Ea": 2.0723e-3, "gan_Eb": 1.4196e-2, "liu_Eb": 9.5213e-3,
                  "gan_Em": 4.0665e-3, "liu_Em": 1.8914e-4, "gan_Es": 4.3357e-4, "liu_Es": 7.4537e-4},
    "trig":      {"gan_Ea": 3.8318e-2, "liu_Ea": 2.4540e-2, "gan_Eb": 3.8146e-2, "liu_Eb": 3.4354e-3,
                  "gan_Em": 6.6718e-4, "liu_Em": 2.8130e-4, "gan_Es": 1.7917e-3, "liu_Es": 2.2179e-4},
    "well":      {"gan_Ea": 5.6902e-2, "liu_Ea": 1.2980e-2, "gan_Eb": 1.8266e-2, "liu_Eb": 2.0697e-3,
                  "gan_Em": 1.2037e-1, "liu_Em": 1.7988e-2, "gan_Es": 2.5084e-2, "liu_Es": 2.2183e-3},
    "exp":       {"gan_Ea": 2.4217e-2, "liu_Ea": 1.6449e-2, "gan_Eb": 3.5840e-2, "liu_Eb": 4.9811e-3,
                  "gan_Em": 1.8862e-3, "liu_Em": 1.1758e-3, "gan_Es": 4.4275e-4, "liu_Es": 2.6745e-5},
    "log":       {"gan_Ea": 6.7650e-2, "liu_Ea": 9.5213e-3, "gan_Eb": 1.9651e-2, "liu_Eb": 2.0723e-3,
                  "gan_Em": 9.2052e-3, "liu_Em": 1.8914e-4, "gan_Es": 3.0957e-3, "liu_Es": 7.4537e-4},
    "ou2":       {"gan_Em": 3.8093e-2, "liu_Em": 8.8535e-3, "gan_Es": 2.4988e-2, "liu_Es": 5.1506e-3},
    "osc":       {"gan_Em": 1.7828e-2, "liu_Em": 1.8628e-3, "gan_Es": 1.1120e-2, "liu_Es": 3.7311e-4},
}

# 5D Coupled OU drift and Rank 1..5 diffusion matrices (Eq. 4.16-4.17 of Liu et al., 2024)
B_5D = np.array([
    [0.2, 1.0, 0.2, 0.4, 0.2],
    [-1.0, 0.0, 0.2, 0.8, -1.0],
    [0.2, 0.2, -0.8, -1.2, 0.2],
    [-0.6, 0.0, 1.2, -0.2, 0.6],
    [0.2, 0.2, 0.6, 0.4, 0.0],
], dtype=np.float64)

SIGMA_5D = np.array([
    np.diag([0.0, 0.0, 1.0, 0.0, 0.0]),
    np.diag([0.0, 0.8, 0.0, 0.0, -0.8]),
    [
        [0.8, 0.2, 0.0, 0.0, 0.0],
        [-0.4, 0.6, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.7, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    [
        [0.7, 0.0, -0.4, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1, 0.0, 0.6, 0.2, -0.1],
        [0.0, 0.0, 0.1, -0.6, 0.2],
        [0.0, 0.0, 0.0, 0.3, 0.8],
    ],
    [
        [0.8, 0.2, 0.1, -0.3, 0.1],
        [-0.3, 0.6, 0.1, 0.0, -0.1],
        [0.2, -0.1, 0.9, 0.1, 0.2],
        [0.1, 0.1, -0.2, 0.7, 0.0],
        [-0.1, 0.1, 0.1, -0.1, 0.5],
    ],
], dtype=np.float64)

X0_5D = np.array([0.3, -0.2, -0.7, 0.5, 0.6], dtype=np.float64)

_SCALAR_SPECS = {
    "ou":        dict(title="1D Ornstein–Uhlenbeck Process", paths=15_000, steps=100, seed=88000,
                      roll_seed=88002, train_range=(0.0, 2.5), T=5.0, x0=1.5, probe=1.5, limit=100.0),
    "gbm":       dict(title="1D Geometric Brownian Motion (Raw Coordinates)", paths=100_000, steps=50, seed=88010,
                      roll_seed=88012, train_range=(0.0, 2.0), T=1.0, x0=0.5, probe=5.0, limit=1e4),
    "nonlinear": dict(title="1D Nonlinear Exponential-Diffusion SDE", paths=150_000, steps=100, seed=88020,
                      roll_seed=88022, train_range=(-1.0, 1.0), T=10.0, x0=-0.4, probe=-0.3, limit=100.0),
    "trig":      dict(title="1D Trigonometric SDE", paths=200_000, steps=100, seed=88030,
                      roll_seed=88032, train_range=(0.35, 0.7), T=10.0, x0=0.6, probe=0.5, limit=100.0),
    "well":      dict(title="1D Bistable Double-Well SDE", paths=100_000, steps=100, seed=41203,
                      roll_seed=41204, train_range=(-2.5, 2.5), T=500.0, x0=1.5, probe=1.5, limit=100.0),
    "exp":       dict(title="1D Exponential-Noise Process", paths=150_000, steps=100, seed=88040,
                      roll_seed=88042, train_range=(0.2, 0.9), T=5.0, x0=0.34, probe=0.34, limit=100.0),
    "log":       dict(title="1D Lognormal-Noise Process (Raw Coordinates)", paths=200_000, steps=100, seed=88050,
                      roll_seed=88052, train_range=(0.1, 2.0), T=5.0, x0=0.4, probe=0.4, limit=100.0),
}


def get_case_meta(case: str) -> dict:
    """Return full benchmark specification (dimension, sample size, step size, horizon, seeds)."""
    if case in _SCALAR_SPECS:
        sp = _SCALAR_SPECS[case]
        return {
            "case": case,
            "title": sp["title"],
            "d": 1,
            "n_train": sp["paths"] * sp["steps"],
            "steps_per_path": sp["steps"],
            "train_range": sp["train_range"],
            "seed": sp["seed"],
            "h": 0.01,
            "T": sp["T"],
            "steps": round(sp["T"] / 0.01),
            "limit": sp["limit"],
            "roll_seed": sp["roll_seed"],
            "x0": np.array([sp["x0"]], dtype=np.float64),
            "probe": np.array([sp["probe"]], dtype=np.float64),
        }
    if case == "ou2":
        return {
            "case": "ou2",
            "title": "2D Coupled Ornstein–Uhlenbeck Process",
            "d": 2,
            "n_train": 35_000_000,
            "h": 0.01,
            "T": 5.0,
            "steps": 500,
            "limit": 100.0,
            "base_seed": 520_000,
            "roll_seed": 621_000,
            "x0": np.array([0.3, 0.4], dtype=np.float64),
            "probe": np.array([0.0, 0.0], dtype=np.float64),
        }
    if case == "osc":
        return {
            "case": "osc",
            "title": "2D Stochastic Harmonic Oscillator (Exact Rotation)",
            "d": 2,
            "n_train": 300_000_000,
            "h": 0.01,
            "T": 6.5,
            "steps": 650,
            "limit": 100.0,
            "base_seed": 530_000,
            "roll_seed": 631_000,
            "x0": np.array([0.3, 0.4], dtype=np.float64),
            "probe": np.array([-0.5, -0.5], dtype=np.float64),
        }
    if case.startswith("ou5_r"):
        rank = int(case[-1])
        assert 1 <= rank <= 5
        return {
            "case": case,
            "rank": rank,
            "title": f"5D Coupled OU Process (Rank-{rank} Diffusion $\\Sigma_{rank}$)",
            "d": 5,
            "n_train": 300_000_000,
            "h": 0.01,
            "T": 5.0,
            "steps": 500,
            "limit": 1e4,
            "base_seed": 550_000 + 10_000 * rank,
            "roll_seed": 910_000 + rank,
            "x0": X0_5D.copy(),
            "probe": X0_5D.copy(),
        }
    raise KeyError(f"Unknown benchmark case: {case}")


def _step_scalar(case: str, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Advance 1D physical states by one time step dt = 0.01."""
    if case == "exp":
        return x + (-0.02 * x + 0.01 * rng.exponential(size=x.shape))
    z = rng.standard_normal(x.shape)
    if case == "ou":
        return x + (0.01 * (1.2 - x) + 0.03 * z)
    if case == "gbm":
        return x * (1.02 + 0.1 * z)
    if case == "nonlinear":
        return x + (-0.05 * x + 0.05 * np.exp(-x * x) * z)
    if case == "trig":
        angle = 2.0 * np.pi * x
        return x + (0.01 * np.sin(angle) + 0.05 * np.cos(angle) * z)
    if case == "well":
        return x + 0.01 * (x * (1.0 - x * x)) + 0.05 * z
    if case == "log":
        y = np.log(x)
        return np.exp(y + (-0.005 - 0.01 * y + 0.03 * z))
    raise KeyError(case)


def _planar_linear_transition(case: str) -> tuple[np.ndarray, np.ndarray]:
    h = 0.01
    if case == "ou2":
        a = np.eye(2) + h * np.array([[-1.0, -0.5], [-1.0, -1.0]])
        q = h * np.diag([1.0, 0.25])
    else:
        c, s = np.cos(h), np.sin(h)
        u = np.sin(2.0 * h) / 4.0
        a = np.array([[c, s], [-s, c]])
        q = 0.01 * np.array([[h / 2.0 - u, s * s / 2.0], [s * s / 2.0, h / 2.0 + u]])
    return a, np.linalg.cholesky(q)


def iter_trajectory_blocks(
    case: str,
    total_n: int,
    device: torch.device,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Stream deterministic blocks (X_t, dY_t, fold_id_t) in raw physical coordinates on `device`.

    Entire trajectories are assigned to 5 disjoint folds (0..4) to prevent intra-trajectory leakage.
    """
    meta = get_case_meta(case)

    if case in _SCALAR_SPECS:
        steps = meta["steps_per_path"]
        lo, hi = meta["train_range"]
        n_paths = max(5, math.ceil(total_n / steps))
        actual_n = min(total_n, n_paths * steps)
        paths_per_blk = 5000
        rng = np.random.default_rng(meta["seed"])
        done_paths = 0
        emitted = 0
        while done_paths < n_paths and emitted < actual_n:
            bp = min(paths_per_blk, n_paths - done_paths)
            x = rng.uniform(lo, hi, size=(bp, 1))
            Xb = np.empty((bp, steps, 1), dtype=np.float64)
            Yb = np.empty((bp, steps, 1), dtype=np.float64)
            for t in range(steps):
                nxt = _step_scalar(case, x, rng)
                Xb[:, t, :] = x
                Yb[:, t, :] = nxt - x
                x = nxt
            p_ids = np.arange(done_paths, done_paths + bp, dtype=np.int64)
            f_traj = np.minimum((p_ids * 5) // n_paths, 4)
            f_blk = np.repeat(f_traj, steps)
            keep = min(bp * steps, actual_n - emitted)
            yield (
                torch.as_tensor(Xb.reshape(-1, 1)[:keep], device=device, dtype=DTYPE),
                torch.as_tensor(Yb.reshape(-1, 1)[:keep], device=device, dtype=DTYPE),
                torch.as_tensor(f_blk[:keep], device=device, dtype=torch.int64),
            )
            done_paths += bp
            emitted += keep
        return

    if case in ("ou2", "osc"):
        a_np, chol_np = _planar_linear_transition(case)
        a_t = torch.as_tensor(a_np, device=device, dtype=DTYPE)
        chol_t = torch.as_tensor(chol_np, device=device, dtype=DTYPE)
        w_np = np.array([4.0, 3.0] if case == "ou2" else [1.5, 1.5], dtype=np.float64)
        w_t = torch.as_tensor(w_np, device=device, dtype=DTYPE)

        ppb = 20_000
        steps = 100
        n_blocks = max(1, math.ceil(total_n / (ppb * steps)))
        base_seed = meta["base_seed"]
        rem = total_n
        for bi in range(n_blocks):
            if rem <= 0:
                break
            g = torch.Generator(device=device).manual_seed(base_seed + bi)
            cur_steps = min(steps, (rem + ppb - 1) // ppb)
            x = (2.0 * torch.rand((ppb, 2), device=device, dtype=DTYPE, generator=g) - 1.0) * w_t
            Xb = torch.empty((cur_steps, ppb, 2), device=device, dtype=DTYPE)
            Yb = torch.empty((cur_steps, ppb, 2), device=device, dtype=DTYPE)
            for t in range(cur_steps):
                z = torch.randn((ppb, 2), device=device, dtype=DTYPE, generator=g)
                nxt = x @ a_t.T + z @ chol_t.T
                Xb[t] = x
                Yb[t] = nxt - x
                x = nxt
            xf = Xb.reshape(-1, 2)
            yf = Yb.reshape(-1, 2)
            keep = min(rem, len(xf))
            if n_blocks >= 5:
                f_val = min((bi * 5) // n_blocks, 4)
                f_t = torch.full((keep,), f_val, device=device, dtype=torch.int64)
            else:
                p_fold = torch.clamp((torch.arange(ppb, device=device, dtype=torch.int64) * 5) // ppb, max=4)
                f_t = p_fold.unsqueeze(0).expand(cur_steps, ppb).reshape(-1)[:keep]
            yield xf[:keep], yf[:keep], f_t
            rem -= keep
        return

    if case.startswith("ou5_r"):
        rank = meta["rank"]
        S_t = torch.as_tensor(SIGMA_5D[rank - 1], device=device, dtype=DTYPE)
        A_t = torch.as_tensor(np.eye(5) + 0.01 * B_5D, device=device, dtype=DTYPE)
        ppb = 20_000
        steps = 100
        n_blocks = max(1, math.ceil(total_n / (ppb * steps)))
        base_seed = meta["base_seed"]
        rem = total_n
        for bi in range(n_blocks):
            if rem <= 0:
                break
            g = torch.Generator(device=device).manual_seed(base_seed + bi)
            cur_steps = min(steps, (rem + ppb - 1) // ppb)
            x = 2.0 * torch.rand((ppb, 5), device=device, dtype=DTYPE, generator=g) - 1.0
            Xb = torch.empty((cur_steps, ppb, 5), device=device, dtype=DTYPE)
            Yb = torch.empty((cur_steps, ppb, 5), device=device, dtype=DTYPE)
            for t in range(cur_steps):
                z = torch.randn((ppb, 5), device=device, dtype=DTYPE, generator=g)
                nxt = x @ A_t.T + 0.1 * (z @ S_t.T)
                Xb[t] = x
                Yb[t] = nxt - x
                x = nxt
            xf = Xb.reshape(-1, 5)
            yf = Yb.reshape(-1, 5)
            keep = min(rem, len(xf))
            if n_blocks >= 5:
                f_val = min((bi * 5) // n_blocks, 4)
                f_t = torch.full((keep,), f_val, device=device, dtype=torch.int64)
            else:
                p_fold = torch.clamp((torch.arange(ppb, device=device, dtype=torch.int64) * 5) // ppb, max=4)
                f_t = p_fold.unsqueeze(0).expand(cur_steps, ppb).reshape(-1)[:keep]
            yield xf[:keep], yf[:keep], f_t
            rem -= keep
        return

    raise KeyError(case)


def _exact_ou5_reference(rank: int, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact discrete-time Lyapunov mean and covariance propagation for 5D Coupled OU."""
    dt = 0.01
    S = SIGMA_5D[rank - 1]
    A = np.eye(5) + dt * B_5D
    Q = dt * (S @ S.T)
    mu = np.zeros((steps + 1, 5), dtype=np.float64)
    cov = np.zeros((steps + 1, 5, 5), dtype=np.float64)
    mu[0] = X0_5D
    for k in range(steps):
        mu[k + 1] = A @ mu[k]
        cov[k + 1] = A @ cov[k] @ A.T + Q
    sd = np.sqrt(np.maximum(cov.diagonal(axis1=1, axis2=2), 0.0))
    return mu, sd, cov


def load_reference(case: str, n_roll_paths: int = 100_000) -> dict:
    """Load ground-truth reference trajectories, evaluation grids, and conditional densities."""
    meta = get_case_meta(case)
    d = meta["d"]
    h = meta["h"]
    steps = meta["steps"]
    x0 = np.tile(meta["x0"], (n_roll_paths, 1))

    if case.startswith("ou5_r"):
        rank = meta["rank"]
        S_mat = SIGMA_5D[rank - 1]
        ref_m, ref_s, ref_cov = _exact_ou5_reference(rank, steps)
        _, _, ref_cov1 = _exact_ou5_reference(rank, 1)
        x1_grid = np.linspace(-1.2, 1.2, 201)
        states = np.tile(X0_5D, (len(x1_grid), 1))
        states[:, 0] = x1_grid
        return {
            "title": meta["title"],
            "initial_label": "$X_0 = (0.3, -0.2, -0.7, 0.5, 0.6)$",
            "h": h,
            "time": np.arange(steps + 1, dtype=np.float64) * h,
            "steps": steps,
            "x0": np.ascontiguousarray(x0, dtype=np.float64),
            "ref_mean": ref_m,
            "ref_std": ref_s,
            "ref_cov": ref_cov,
            "ref_cov1": ref_cov1[1],
            "states": states,
            "ref_inc_mean": h * (states @ B_5D.T),
            "ref_inc_std": np.tile(np.sqrt(np.diag(h * (S_mat @ S_mat.T))), (len(x1_grid), 1)),
            "probe": X0_5D.copy(),
            "is_1d": False,
            "is_5d": True,
        }

    ref_file = REF_DIR / f"{case}.npz"
    with np.load(ref_file, allow_pickle=False) as z:
        pl = {k: (v.item() if v.ndim == 0 else v.copy()) for k, v in z.items()}

    ref = {
        "title": meta["title"],
        "initial_label": str(pl["initial"]),
        "h": h,
        "time": pl["time"],
        "steps": len(pl["time"]) - 1,
        "x0": np.ascontiguousarray(x0, dtype=np.float64),
        "ref_mean": pl["reference_mean"],
        "ref_std": pl["reference_std"],
        "states": pl["states"],
        "ref_inc_mean": pl["reference_increment_mean"],
        "ref_inc_std": pl["reference_increment_std"],
        "probe": np.asarray(pl["probe"], dtype=np.float64).reshape(-1),
        "is_1d": (d == 1),
        "is_5d": False,
    }
    if d == 1:
        ref["pdf_x"] = pl["pdf_x"]
        ref["pdf_ref"] = pl["pdf_reference"]
    else:
        ref["pdf_axes"] = pl["pdf_axes"]
        ref["ref_counts"] = pl["reference_counts"]
        ref["ref_size"] = int(pl["reference_size"])
        ref["pdf_bandwidth"] = pl["pdf_bandwidth"]
    return ref
