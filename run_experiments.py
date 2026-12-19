"""Command-line benchmark runner for the GTransNet Closed-Form SDE Flow-Map suite.

Usage examples:
  # Quick verification on 1D OU and Geometric Brownian Motion (~35 seconds on GPU)
  python run_experiments.py --cases ou,gbm

  # Full 14-benchmark reproduction (1.5M to 300M pairs per system, default N_1=1000 -> N_2=200)
  python run_experiments.py --cases all
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks import (
    BENCHMARK_ORDER,
    PUBLISHED_BASELINES,
    get_case_meta,
    iter_trajectory_blocks,
    load_reference,
)
from gtransnet_flowmap import (
    DEVICE,
    compute_1d_wasserstein1,
    evaluate_conditional,
    fit_flowmap,
    rollout_flowmap,
)
import plotting

HERE = Path(__file__).resolve().parent


def _finite_or_none(val) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def run_benchmark(case: str, n1: int, n2: int, figures_dir: Path, device: torch.device = DEVICE) -> dict:
    """Fit, evaluate, roll out, and plot a single benchmark case."""
    t0 = time.perf_counter()
    meta = get_case_meta(case)
    d = meta["d"]
    h = meta["h"]
    sq_h = math.sqrt(h)
    n_obs = int(meta["n_train"])
    n_roll = 50_000 if case == "well" else 100_000

    ref = load_reference(case, n_roll_paths=n_roll)
    steps = ref["steps"]

    print(
        f"\n=== [{case}] N={n_obs:,}, d={d}, GTransNet({n1}->{n2}), steps={steps:,}, n_roll={n_roll:,} ===",
        flush=True,
    )
    model, bank = fit_flowmap(
        lambda total_n: iter_trajectory_blocks(case, total_n=total_n, device=device),
        d=d,
        n_obs=n_obs,
        layer_widths=(n1, n2),
        device=device,
    )
    fit_s = float(model["fit_total_s"])
    lp_val = float(model["lam_p"])

    ev = evaluate_conditional(model, bank, ref["states"], ref["probe"], device=device)
    ref_a = ref["ref_inc_mean"] / h
    ref_b = ref["ref_inc_std"] / sq_h
    est_a = ev["inc_mean"] / h
    est_b = ev["inc_std"] / sq_h
    Ea = float(np.linalg.norm(est_a - ref_a) / max(np.linalg.norm(ref_a), 1e-15))
    Eb = float(np.linalg.norm(est_b - ref_b) / max(np.linalg.norm(ref_b), 1e-15))
    one_w1 = (
        compute_1d_wasserstein1(ref["pdf_x"], ref["pdf_ref"], ev["probe_atoms"], ev["probe_weights"])
        if d == 1
        else None
    )

    ro = rollout_flowmap(
        model,
        bank,
        ref["x0"],
        steps=steps,
        seed=meta["roll_seed"],
        limit=meta["limit"],
        record_single_path=(case == "well"),
        device=device,
    )

    surv = float(ro["count"][-1] / n_roll)
    ref_m = ref["ref_mean"]
    ref_s = ref["ref_std"]
    Em = _finite_or_none(np.linalg.norm(ro["m"][-1] - ref_m[-1])) if surv > 0 else None
    Es = _finite_or_none(np.linalg.norm(ro["s"][-1] - ref_s[-1])) if surv > 0 else None
    m_rmse = (
        _finite_or_none(np.sqrt(np.mean(np.sum((ro["m"] - ref_m) ** 2, axis=1))))
        if np.isfinite(ro["m"]).all()
        else None
    )
    s_rmse = (
        _finite_or_none(np.sqrt(np.mean(np.sum((ro["s"] - ref_s) ** 2, axis=1))))
        if np.isfinite(ro["s"]).all()
        else None
    )

    # Table-2 evaluation horizon of Liu et al. (2024): t=4.0 for 1D OU, t=300.0 for double-well
    Em_table, Es_table = Em, Es
    if case == "ou":
        Em_table = _finite_or_none(abs(ro["m"][400, 0] - ref_m[400, 0]))
        Es_table = _finite_or_none(abs(ro["s"][400, 0] - ref_s[400, 0]))
    elif case == "well":
        Em_table = _finite_or_none(abs(ro["m"][30000, 0] - ref_m[30000, 0]))
        Es_table = _finite_or_none(abs(ro["s"][30000, 0] - ref_s[30000, 0]))

    cov1_rel = covT_rel = None
    if ref.get("is_5d"):
        cov1_rel = float(np.linalg.norm(ev["probe_cov"] - ref["ref_cov1"]) / np.linalg.norm(ref["ref_cov1"]))
        end_v = ro["end"][np.isfinite(ro["end"]).all(axis=1)]
        if len(end_v) >= 20:
            cov_e = np.cov(end_v, rowvar=False)
            covT_rel = float(np.linalg.norm(cov_e - ref["ref_cov"][-1]) / np.linalg.norm(ref["ref_cov"][-1]))

    case_fig_dir = figures_dir / case
    case_fig_dir.mkdir(parents=True, exist_ok=True)
    meta_note = (
        f"$N = {n_obs:,}$, GTransNet $({n1}\\to {n2})$, "
        f"$(\\lambda_m^*, \\lambda_v^*, \\lambda_p^*) = "
        f"({np.median(model['lam_m']):.1e}, {np.median(model['lam_v']):.1e}, {lp_val:.3g})$"
    )
    plotting.plot_rollout(ref, ro, meta_note, case_fig_dir / "fig1_rollout.png", is_well=(case == "well"))
    plotting.plot_conditional(ref, ev, meta_note, case_fig_dir / "fig2_conditional.png")
    plotting.plot_coefficients(ref, ev, meta_note, case_fig_dir / "fig3_coefficients.png")

    lb = PUBLISHED_BASELINES.get(case, {})
    rec = {
        "case": case,
        "title": meta["title"],
        "d": d,
        "n_obs": n_obs,
        "n_bank": int(bank["n_bank"]),
        "layer_widths": [n1, n2],
        "h": h,
        "T": meta["T"],
        "steps": steps,
        "n_roll": n_roll,
        "lam_m_med": float(np.median(model["lam_m"])),
        "lam_v_med": float(np.median(model["lam_v"])),
        "lam_p": lp_val,
        "envelope_sum": float(bank["envelope_sum"]),
        "Ea": _finite_or_none(Ea),
        "Eb": _finite_or_none(Eb),
        "liu_Ea": lb.get("liu_Ea"),
        "liu_Eb": lb.get("liu_Eb"),
        "gan_Ea": lb.get("gan_Ea"),
        "gan_Eb": lb.get("gan_Eb"),
        "one_W1": _finite_or_none(one_w1),
        "Em": Em,
        "Es": Es,
        "Em_table": Em_table,
        "Es_table": Es_table,
        "liu_Em": lb.get("liu_Em"),
        "liu_Es": lb.get("liu_Es"),
        "gan_Em": lb.get("gan_Em"),
        "gan_Es": lb.get("gan_Es"),
        "mean_rmse": m_rmse,
        "std_rmse": s_rmse,
        "cov1_rel": cov1_rel,
        "covT_rel": covT_rel,
        "survival_rate": surv,
        "neg_path_frac": float(ro["negative_paths"] / n_roll) if d == 1 else 0.0,
        "neg_var_frac": float(bank["neg_var_frac"]),
        "acceptance_rate": float(ro["acceptance_rate"]),
        "fit_s": fit_s,
        "roll_s": float(ro["elapsed_s"]),
        "total_s": time.perf_counter() - t0,
    }
    print(
        f"  -> [DONE] lams=({rec['lam_m_med']:.1e}, {rec['lam_v_med']:.1e}, {lp_val:.3g}), "
        f"W_bar={rec['envelope_sum']:.2f}, accept={100*rec['acceptance_rate']:.1f}%, "
        f"Ea={100*Ea:.2f}%"
        + (f" (Liu {100*rec['liu_Ea']:.2f}%)" if rec["liu_Ea"] else "")
        + f", Eb={100*Eb:.2f}%"
        + (f" (Liu {100*rec['liu_Eb']:.2f}%)" if rec["liu_Eb"] else "")
        + (f", cov1={100*cov1_rel:.2f}%, covT={100*covT_rel:.2f}%" if cov1_rel is not None else "")
        + f", Em={Em_table:.4g}, Es={Es_table:.4g}, time={rec['total_s']:.1f}s",
        flush=True,
    )

    del model, bank, ev, ro
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def _write_summary_csv(records: list[dict], csv_path: Path) -> None:
    if not records:
        return
    fields = [
        "case", "d", "n_obs", "n_bank", "lam_m_med", "lam_v_med", "lam_p",
        "envelope_sum", "acceptance_rate", "Ea", "liu_Ea", "gan_Ea",
        "Eb", "liu_Eb", "gan_Eb", "one_W1", "Em_table", "liu_Em", "gan_Em",
        "Es_table", "liu_Es", "gan_Es", "cov1_rel", "covT_rel",
        "survival_rate", "fit_s", "roll_s", "total_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="GTransNet Closed-Form SDE Flow-Map Benchmark Suite")
    parser.add_argument(
        "--cases",
        type=str,
        default="all",
        help="Comma-separated benchmark names or 'all' (default: 'all')",
    )
    parser.add_argument("--n1", type=int, default=1000, help="First hidden-layer width N_1 (default: 1000)")
    parser.add_argument("--n2", type=int, default=200, help="Output feature width N_2 (default: 200)")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results", help="Output directory for JSON/CSV")
    parser.add_argument("--figures-dir", type=Path, default=HERE / "figures", help="Output directory for PNG figures")
    parser.add_argument("--overwrite", action="store_true", help="Recompute benchmarks even if already saved")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.results_dir / "metrics.json"
    csv_path = args.results_dir / "summary.csv"

    existing: dict[str, dict] = {}
    if json_path.exists():
        for rec in json.loads(json_path.read_text(encoding="utf-8")):
            existing[rec["case"]] = rec

    target_cases = BENCHMARK_ORDER if args.cases == "all" else [c.strip() for c in args.cases.split(",") if c.strip()]
    for case in target_cases:
        if case in existing and not args.overwrite:
            print(f"[SKIP] {case} already present in {json_path.name} (pass --overwrite to recompute)", flush=True)
            continue
        rec = run_benchmark(case, n1=args.n1, n2=args.n2, figures_dir=args.figures_dir)
        existing[case] = rec
        ordered = [existing[k] for k in BENCHMARK_ORDER if k in existing] + [
            v for k, v in existing.items() if k not in BENCHMARK_ORDER
        ]
        json_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
        _write_summary_csv(ordered, csv_path)

    print(f"\nSaved metrics to {json_path} and {csv_path}.", flush=True)


if __name__ == "__main__":
    main()
