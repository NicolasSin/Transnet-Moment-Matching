"""Automated mathematical and repository verification suite.

Run from the repository root:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmarks
import gtransnet_flowmap as gfm


class GTransNetFlowMapTests(unittest.TestCase):
    def test_gtransnet_global_feature_bound(self) -> None:
        """Output features must satisfy |psi_{2,j}(u)| <= sqrt(2 / N_2) for any u in R^d."""
        rng = np.random.default_rng(42)
        for d, n2 in ((1, 200), (5, 200)):
            net = gfm.make_gtransnet_weights(d, layer_widths=(1000, n2), r_proj=2.5, seed=123)
            net_gpu = gfm.weights_to_gpu(net, device=gfm.DEVICE, dtype=torch.float32)
            u = torch.as_tensor(rng.normal(0.0, 25.0, size=(512, d)), device=gfm.DEVICE, dtype=torch.float32)
            psi = gfm.eval_psi_gpu(u, net_gpu, scaled=True).cpu().numpy()
            amp = math.sqrt(2.0 / n2)
            self.assertEqual(psi.shape, (512, n2))
            self.assertLessEqual(float(np.abs(psi).max()), amp + 1e-6)

    def test_schur_kfold_cv_matches_direct_solves(self) -> None:
        """Schur-complement 5-fold RidgeCV must match brute-force fold linear solves."""
        rng = np.random.default_rng(7)
        p, d_y = 18, 3
        pen = np.r_[0.0, np.full(2, 1e-5), np.ones(p - 3)]
        P_mat = np.diag(pen)
        grid = np.array([1e-4, 1e-2, 1.0])

        Gs, Zs, Y2s, ns = [], [], [], []
        for _ in range(5):
            nk = 200
            X = rng.standard_normal((nk, p))
            X[:, 0] = 1.0
            Y = rng.standard_normal((nk, d_y))
            Gs.append(X.T @ X)
            Zs.append(X.T @ Y)
            Y2s.append((Y * Y).sum(axis=0))
            ns.append(nk)

        W_schur, lams_schur, mean_L = gfm.schur_kfold_cv(Gs, Zs, Y2s, ns, pen, grid)
        n_tot = sum(ns)
        G_tot, Z_tot = sum(Gs), sum(Zs)

        expected_L = np.zeros((len(grid), d_y))
        for ci, lam in enumerate(grid):
            for k in range(5):
                ntr = float(n_tot - ns[k])
                W_k = np.linalg.solve((G_tot - Gs[k]) / ntr + lam * P_mat, (Z_tot - Zs[k]) / ntr)
                err = Y2s[k] - 2.0 * np.sum(Zs[k] * W_k, axis=0) + np.sum(W_k * (Gs[k] @ W_k), axis=0)
                expected_L[ci] += (ns[k] / n_tot) * (err / ns[k])

        np.testing.assert_allclose(mean_L, expected_L, rtol=1e-11, atol=1e-12)
        expected_lams = grid[np.argmin(expected_L, axis=0)]
        np.testing.assert_allclose(lams_schur, expected_lams)
        for r in range(d_y):
            w_ref = np.linalg.solve(G_tot / n_tot + expected_lams[r] * P_mat, Z_tot[:, r] / n_tot)
            np.testing.assert_allclose(W_schur[:, r], w_ref, rtol=1e-12, atol=1e-13)

    def test_woodbury_stage3_matches_explicit_inverse(self) -> None:
        """Woodbury Stage-3 query q(x) must match explicit matrix inversion."""
        rng = np.random.default_rng(19)
        m_rows, nf, lp, n_bank = 600, 32, 0.05, 500
        Phi = np.column_stack([np.ones(m_rows), np.tanh(rng.standard_normal((m_rows, nf))) * math.sqrt(2.0 / nf)])
        G_p = (Phi.T @ Phi) / m_rows
        wb = gfm.compute_woodbury_stage3(G_p, lp)
        wb_gpu = {
            "g00": wb["g00"],
            "lp": wb["lp"],
            "c": torch.as_tensor(wb["c"], device=gfm.DEVICE, dtype=gfm.DTYPE),
            "V_k": torch.as_tensor(wb["V_k"], device=gfm.DEVICE, dtype=gfm.DTYPE),
            "w_k": torch.as_tensor(wb["w_k"], device=gfm.DEVICE, dtype=gfm.DTYPE),
        }
        psi_q = np.tanh(rng.standard_normal((25, nf))) * math.sqrt(2.0 / nf)
        q_wb = gfm.compute_q_x_gpu(torch.as_tensor(psi_q, device=gfm.DEVICE, dtype=gfm.DTYPE), wb_gpu, n_bank).cpu().numpy()

        P_p = np.diag(np.r_[0.0, np.ones(nf)])
        Fp_q = np.column_stack([np.ones(len(psi_q)), psi_q])
        q_ref = (Fp_q @ np.linalg.inv(G_p + lp * P_p)) / n_bank
        np.testing.assert_allclose(q_wb, q_ref, rtol=1e-11, atol=1e-12)

    def test_end_to_end_fit_envelope_and_rollout(self) -> None:
        """End-to-end 1D OU mini-fit must satisfy global envelope bounds and stable rollout."""
        model, bank = gfm.fit_flowmap(
            lambda n: benchmarks.iter_trajectory_blocks("ou", total_n=n, device=gfm.DEVICE),
            d=1,
            n_obs=25_000,
            layer_widths=(256, 64),
        )
        ref = benchmarks.load_reference("ou", n_roll_paths=2000)

        # Verify global upper envelope dominates exact kernel weights at arbitrary test states
        probe_states = np.linspace(-1.0, 4.0, 17).reshape(-1, 1)
        u = (torch.as_tensor(probe_states, device=gfm.DEVICE, dtype=gfm.DTYPE) - torch.as_tensor(model["m"], device=gfm.DEVICE)) / torch.as_tensor(model["s"], device=gfm.DEVICE)
        net_f32 = gfm.weights_to_gpu(model["net"], device=gfm.DEVICE, dtype=torch.float32)
        psi_q = gfm.eval_psi_gpu(u.to(torch.float32), net_f32, scaled=True).to(gfm.DTYPE)
        wb = model["wb"]
        wb_gpu = {
            "g00": wb["g00"],
            "lp": wb["lp"],
            "c": torch.as_tensor(wb["c"], device=gfm.DEVICE, dtype=gfm.DTYPE),
            "V_k": torch.as_tensor(wb["V_k"], device=gfm.DEVICE, dtype=gfm.DTYPE),
            "w_k": torch.as_tensor(wb["w_k"], device=gfm.DEVICE, dtype=gfm.DTYPE),
        }
        q_x = gfm.compute_q_x_gpu(psi_q, wb_gpu, n_bank=bank["n_bank"]).cpu().numpy()
        Fp_bank = np.column_stack([np.ones(bank["n_bank"]), bank["psi_cache_f32"].astype(np.float64)])
        W = np.maximum(q_x @ Fp_bank.T, 0.0)
        self.assertTrue(np.all(W <= bank["envelopes"][None, :] + 1e-12))

        ev = gfm.evaluate_conditional(model, bank, ref["states"], ref["probe"])
        self.assertAlmostEqual(float(ev["probe_weights"].sum()), 1.0, places=12)

        ro = gfm.rollout_flowmap(model, bank, ref["x0"], steps=50, seed=88002)
        self.assertEqual(int(ro["count"][-1]), 2000)
        self.assertLess(abs(float(ro["m"][-1, 0] - ref["ref_mean"][50, 0])), 0.03)

    def test_archived_results_and_figures(self) -> None:
        """All 14 benchmark metrics, 42 figures, and 28 experiment pages must be present."""
        metrics_path = ROOT / "results" / "metrics.json"
        csv_path = ROOT / "results" / "summary.csv"
        self.assertTrue(metrics_path.exists())
        self.assertTrue(csv_path.exists())

        records = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual([r["case"] for r in records], benchmarks.BENCHMARK_ORDER)
        for rec in records:
            case = rec["case"]
            self.assertEqual(rec["survival_rate"], 1.0)
            for fn in ("fig1_rollout.png", "fig2_conditional.png", "fig3_coefficients.png"):
                self.assertTrue((ROOT / "figures" / case / fn).exists(), f"Missing {case}/{fn}")
            self.assertTrue((ROOT / "experiments" / case / "README.md").exists())
            self.assertTrue((ROOT / "experiments" / case / "README_zh.md").exists())


if __name__ == "__main__":
    unittest.main()
