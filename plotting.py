"""Publication-grade 3-figure diagnostic suite for 1D, 2D, and 5D SDE benchmarks.

For each benchmark system, generates:
  1. fig1_rollout.png      — Long-term rollout (ensemble mean & +/- 1 SD vs reference)
  2. fig2_conditional.png  — One-step conditional distribution at the probe state
  3. fig3_coefficients.png — Effective drift a(x) and effective diffusion b(x)
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.ndimage import gaussian_filter

from benchmarks import B_5D

BLUE = "#185DAE"
ORANGE = "#E76F21"
GREEN = "#298342"
RED = "#C6383D"
SHADE = "#D6E5F3"
HIST_FILL = "#F8C7A6"
HIST_EDGE = "#D45D18"
INK = "#142D42"
SUB = "#465D70"
TEAL = "#06756A"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.2,
    "axes.labelpad": 3.0,
    "axes.formatter.useoffset": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#556674",
    "text.color": INK,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "mathtext.fontset": "cm",
    "path.simplify": False,
}


def _sheet(title: str, heading: str, subtitle: str, width: float, height: float) -> Figure:
    fig = Figure(figsize=(width, height), facecolor="white")
    top = 1.0 - 0.24 / height
    sub_fs = 9.8 if len(subtitle) <= 130 else (8.7 if len(subtitle) <= 165 else 8.0)
    fig.text(0.032, top, title, fontsize=13.6, fontfamily="DejaVu Serif", fontweight="bold", va="center", color=INK)
    fig.text(0.968, top, heading, ha="right", va="center", fontsize=11.5, color=TEAL, fontweight="bold")
    fig.text(0.032, 1.0 - 0.54 / height, subtitle, fontsize=sub_fs, va="center", color=SUB)
    return fig


def _panel(fig: Figure, rect, nx: int = 6, ny: int = 5):
    ax = fig.add_axes(rect)
    ax.xaxis.set_major_locator(MaxNLocator(nx, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(ny, min_n_ticks=3))
    ax.grid(True, color="#E4EBF1", linewidth=0.55)
    ax.set_axisbelow(True)
    return ax


def _legend_bar(fig: Figure, items, y_in_from_top: float = 0.88):
    fig.legend(
        handles=items,
        loc="center",
        ncol=len(items),
        handlelength=2.2,
        handletextpad=0.55,
        columnspacing=1.5,
        fontsize=10.0,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0 - y_in_from_top / fig.get_figheight()),
    )


def plot_rollout(ref: dict, ro: dict, meta_note: str, out_path: Path, is_well: bool = False) -> None:
    """Render Figure 1: Long-Term Rollout."""
    t = ref["time"]
    ref_m = ref["ref_mean"]
    ref_s = ref["ref_std"]
    mod_m = ro["m"]
    mod_s = ro["s"]
    cnt = ro["count"]
    d = ref_m.shape[1]
    n0 = int(cnt[0])
    n_end = int(cnt[-1])
    neg = int(ro.get("negative_paths", 0))

    subtitle = f'{ref["initial_label"]}   |   {n0:,} rollout paths   |   $\\Delta t = {ref["h"]:g}$   |   {meta_note}'
    if n_end < n0:
        subtitle += f"   |   Survived: {n_end:,}/{n0:,}"
    is_pos_domain = any(k in ref["title"] for k in ("Geometric", "Exponential-Noise", "Lognormal"))
    if neg > 0 and d == 1 and is_pos_domain:
        subtitle += f"   |   Paths ever < 0: {neg:,} ({100.0 * neg / n0:.2f}%)"

    legend_items = [
        Line2D([], [], color=BLUE, lw=2.0, label="Reference mean"),
        Line2D([], [], color=ORANGE, lw=1.6, ls="--", label="Learned mean"),
        Line2D([], [], color=GREEN, lw=1.3, label="Reference − 1 SD"),
        Line2D([], [], color=RED, lw=1.3, label="Reference + 1 SD"),
        Patch(facecolor=SHADE, label="Learned ± 1 SD"),
    ]

    with mpl.rc_context(STYLE):
        if d == 5:
            width, height = 12.2, 7.45
            fig = _sheet(ref["title"], "1. Long-Term Rollout", subtitle, width, height)
            _legend_bar(fig, legend_items, y_in_from_top=0.88)

            pw, ph = 0.258, 0.305
            xs = [0.062, 0.388, 0.714]
            ys = [0.515, 0.080]
            for j in range(5):
                r_i, c_i = divmod(j, 3)
                ax = _panel(fig, [xs[c_i], ys[r_i], pw, ph], nx=5, ny=4)
                rm, rs = ref_m[:, j], ref_s[:, j]
                mm, ms = mod_m[:, j], mod_s[:, j]
                ax.fill_between(t, mm - ms, mm + ms, color=SHADE, lw=0)
                ax.plot(t, rm, color=BLUE, lw=1.8)
                ax.plot(t, mm, color=ORANGE, lw=1.45, ls="--")
                ax.plot(t, rm - rs, color=GREEN, lw=1.15)
                ax.plot(t, rm + rs, color=RED, lw=1.15)
                ax.set_title(f"Coordinate $X_{j+1}(t)$", fontsize=10.5, pad=5)
                ax.set_xlabel("Time $t$")
                ax.set_ylabel(f"$X_{j+1}$")
                ax.margins(x=0.02, y=0.07)

            ax6 = _panel(fig, [xs[2], ys[1], pw, ph], nx=4, ny=4)
            end_v = ro["end"][np.isfinite(ro["end"]).all(axis=1)]
            cov_est = np.cov(end_v, rowvar=False)
            cov_true = ref["ref_cov"][-1]
            cov_rel = np.linalg.norm(cov_est - cov_true) / np.linalg.norm(cov_true)
            lo_c = min(cov_true.min(), cov_est.min())
            hi_c = max(cov_true.max(), cov_est.max())
            pad_c = 0.08 * max(hi_c - lo_c, 1e-6)
            ax6.plot([lo_c - pad_c, hi_c + pad_c], [lo_c - pad_c, hi_c + pad_c], color="#7A8B99", ls="--", lw=1.1)
            diag_m = np.eye(5, dtype=bool)
            ax6.scatter(cov_true[~diag_m], cov_est[~diag_m], color=BLUE, s=36, alpha=0.85, label="Off-diag")
            ax6.scatter(cov_true[diag_m], cov_est[diag_m], color=ORANGE, s=46, marker="s", label="Diagonal")
            ax6.set_title(f"Terminal $5\\times 5$ Cov (rel err {100*cov_rel:.2f}%)", fontsize=10.2, pad=4)
            ax6.set_xlabel("Reference $\\mathrm{Cov}_{ij}(T)$")
            ax6.set_ylabel("Learned $\\mathrm{Cov}_{ij}(T)$")
            ax6.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.9)
            fig.savefig(out_path, dpi=220, facecolor="white")
            fig.clear()
            return

        if is_well and ro.get("sample_traj") is not None:
            width, height = 11.4, 4.75
            fig = _sheet(ref["title"], "1. Long-Term Rollout", subtitle, width, height)
            _legend_bar(fig, legend_items, y_in_from_top=0.88)

            ax1 = _panel(fig, [0.068, 0.135, 0.425, 0.60], nx=6, ny=5)
            rm, rs = ref_m[:, 0], ref_s[:, 0]
            mm, ms = mod_m[:, 0], mod_s[:, 0]
            ax1.fill_between(t, mm - ms, mm + ms, color=SHADE, lw=0)
            ax1.plot(t, rm, color=BLUE, lw=1.7)
            ax1.plot(t, mm, color=ORANGE, lw=1.4, ls="--")
            ax1.plot(t, rm - rs, color=GREEN, lw=1.1)
            ax1.plot(t, rm + rs, color=RED, lw=1.1)
            ax1.set_title("Ensemble Mean & $\\pm 1$ SD ($T=500$, 50,000 steps)", fontsize=10.5, pad=4)
            ax1.set_xlabel("Time $t$")
            ax1.set_ylabel("$X_t$")
            ax1.margins(x=0.02, y=0.07)

            ax2 = _panel(fig, [0.555, 0.135, 0.415, 0.60], nx=6, ny=5)
            ax2.plot(t[::5], ro["sample_traj"][::5, 0], color=BLUE, lw=0.72)
            ax2.axhline(1.0, color=ORANGE, ls="--", lw=1.1, alpha=0.85)
            ax2.axhline(-1.0, color=ORANGE, ls="--", lw=1.1, alpha=0.85)
            ax2.set_title("Single Learned Trajectory (Inter-Well Transitions)", fontsize=10.5, pad=4)
            ax2.set_xlabel("Time $t$")
            ax2.set_ylabel("$X_t$")
            ax2.set_ylim(-2.35, 2.35)
            ax2.margins(x=0.02)
            fig.savefig(out_path, dpi=220, facecolor="white")
            fig.clear()
            return

        width = {1: 10.6, 2: 11.4}[d]
        height = 4.55
        fig = _sheet(ref["title"], "1. Long-Term Rollout", subtitle, width, height)
        _legend_bar(fig, legend_items, y_in_from_top=0.88)

        lw = 1.65 if len(t) <= 2000 else 1.15
        for j in range(d):
            left = 0.072 + j * (0.915 / d)
            w_ax = (0.915 / d) - (0.045 if d == 1 else 0.068)
            ax = _panel(fig, [left, 0.14, w_ax, 0.595], nx=6, ny=5)
            rm, rs = ref_m[:, j], ref_s[:, j]
            mm, ms = mod_m[:, j], mod_s[:, j]
            ax.fill_between(t, mm - ms, mm + ms, color=SHADE, lw=0)
            ax.plot(t, rm, color=BLUE, lw=lw * 1.25)
            ax.plot(t, mm, color=ORANGE, lw=lw, ls="--")
            ax.plot(t, rm - rs, color=GREEN, lw=lw * 0.85)
            ax.plot(t, rm + rs, color=RED, lw=lw * 0.85)
            ax.set_xlabel("Time $t$")
            ax.set_ylabel(f"$X_{j+1}(t)$" if d > 1 else "$X_t$")
            vals = np.concatenate([rm - rs, rm + rs, mm - ms, mm + ms])
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                lo, hi = float(vals.min()), float(vals.max())
                mid = 0.5 * (lo + hi)
                rad = max(0.57 * (hi - lo), 1e-8)
                ax.set_ylim(mid - rad, mid + rad)
            ax.margins(x=0.02)

        fig.savefig(out_path, dpi=220, facecolor="white")
        fig.clear()


def plot_conditional(ref: dict, ev: dict, meta_note: str, out_path: Path) -> None:
    """Render Figure 2: One-Step Conditional Distribution."""
    probe = ref["probe"]
    d = len(probe)
    vals = [f"{v:.4g}" for v in probe]
    cur_str = vals[0] if d == 1 else "(" + ", ".join(vals) + ")"

    with mpl.rc_context(STYLE):
        if ref.get("is_5d"):
            width, height = 11.8, 5.15
            subtitle = f"One-step conditional covariance & marginal law given $X_t = {cur_str}$   |   $\\Delta t = {ref['h']:g}$   |   {meta_note}"
            fig = _sheet(ref["title"], "2. Conditional Distribution", subtitle, width, height)

            cov_true = ref["ref_cov1"] * 100.0
            cov_est = ev["probe_cov"] * 100.0
            vmax = max(np.abs(cov_true).max(), np.abs(cov_est).max(), 1e-8)

            ax1 = fig.add_axes([0.06, 0.14, 0.25, 0.62])
            ax1.imshow(cov_true, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax1.set_title("Reference $\\mathrm{Cov}(\\Delta X)/\\Delta t$", fontsize=10.5, pad=6)
            ax1.set_xticks(range(5))
            ax1.set_yticks(range(5))
            ax1.set_xticklabels([f"$X_{i+1}$" for i in range(5)])
            ax1.set_yticklabels([f"$X_{i+1}$" for i in range(5)])
            for i in range(5):
                for j in range(5):
                    v_ij = 0.0 if abs(cov_true[i, j]) < 0.005 else cov_true[i, j]
                    ax1.text(
                        j, i, f"{v_ij:.2f}", ha="center", va="center", fontsize=8.0,
                        color="white" if abs(cov_true[i, j]) > 0.55 * vmax else INK,
                    )

            ax2 = fig.add_axes([0.36, 0.14, 0.25, 0.62])
            ax2.imshow(cov_est, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            cov1_err = np.linalg.norm(cov_est - cov_true) / np.linalg.norm(cov_true)
            ax2.set_title(f"Learned (rel err {100*cov1_err:.2f}%)", fontsize=10.5, pad=6)
            ax2.set_xticks(range(5))
            ax2.set_yticks(range(5))
            ax2.set_xticklabels([f"$X_{i+1}$" for i in range(5)])
            ax2.set_yticklabels([f"$X_{i+1}$" for i in range(5)])
            for i in range(5):
                for j in range(5):
                    v_ij = 0.0 if abs(cov_est[i, j]) < 0.005 else cov_est[i, j]
                    ax2.text(
                        j, i, f"{v_ij:.2f}", ha="center", va="center", fontsize=8.0,
                        color="white" if abs(cov_est[i, j]) > 0.55 * vmax else INK,
                    )

            active_c = int(np.argmax(np.diag(ref["ref_cov1"])))
            ax3 = _panel(fig, [0.685, 0.14, 0.28, 0.62], nx=5, ny=5)
            mu_true = float(probe[active_c] + 0.01 * (B_5D[active_c] @ probe))
            sd_true = math.sqrt(float(ref["ref_cov1"][active_c, active_c]))
            xx = np.linspace(mu_true - 4.0 * sd_true, mu_true + 4.0 * sd_true, 400)
            pdf_t = np.exp(-0.5 * ((xx - mu_true) / sd_true) ** 2) / (math.sqrt(2.0 * math.pi) * sd_true)
            edges = np.linspace(xx[0], xx[-1], 91)
            dens_m, _ = np.histogram(ev["probe_atoms"][:, active_c], bins=edges, weights=ev["probe_weights"], density=True)
            ax3.stairs(dens_m, edges, fill=True, facecolor=HIST_FILL, edgecolor=HIST_EDGE, lw=0.7, alpha=0.85, label="Learned")
            ax3.plot(xx, pdf_t, color=BLUE, lw=2.0, label="Reference")
            ax3.set_title(f"1-Step Marginal $X_{active_c+1}(t+\\Delta t)$", fontsize=10.5, pad=6)
            ax3.set_xlabel(f"$X_{active_c+1}$")
            ax3.set_ylabel("Density")
            ax3.set_ylim(bottom=0)
            ax3.legend(loc="upper right", fontsize=9.2, frameon=True, framealpha=0.92)

            fig.savefig(out_path, dpi=220, facecolor="white")
            fig.clear()
            return

        if d == 1:
            width, height = 10.6, 4.45
            subtitle = f"One-step conditional law of $X_{{t+\\Delta t}}$ given $X_t = {cur_str}$   |   $\\Delta t = {ref['h']:g}$   |   {meta_note}"
            fig = _sheet(ref["title"], "2. Conditional Distribution", subtitle, width, height)
            ax = _panel(fig, [0.078, 0.14, 0.888, 0.65], nx=6, ny=5)
            y_grid = ref["pdf_x"]
            ref_pdf = ref["pdf_ref"]
            edges = np.linspace(y_grid[0], y_grid[-1], 121)
            dens, _ = np.histogram(ev["probe_atoms"][:, 0], bins=edges, weights=ev["probe_weights"], density=True)
            ax.stairs(dens, edges, fill=True, facecolor=HIST_FILL, edgecolor=HIST_EDGE, lw=0.75, alpha=0.82, label="Learned")
            ax.plot(y_grid, ref_pdf, color=BLUE, lw=2.1, label="Reference")
            ymax = max(float(ref_pdf.max()), float(dens.max())) * 1.10
            ax.set(xlim=(y_grid[0], y_grid[-1]), ylim=(0.0, ymax), xlabel="$X_{t+\\Delta t}$", ylabel="Probability Density")
            ax.legend(loc="upper right", fontsize=10.0, frameon=True, framealpha=0.92)
            fig.savefig(out_path, dpi=220, facecolor="white")
            fig.clear()
            return

        subtitle = f"One-step joint law of $X_{{t+\\Delta t}}$ given $X_t = {cur_str}$   |   $\\Delta t = {ref['h']:g}$   |   {meta_note}"
        width, height = 11.4, 5.25
        fig = _sheet(ref["title"], "2. Conditional Distribution", subtitle, width, height)

        xg, yg = ref["pdf_axes"]
        step = np.array([xg[1] - xg[0], yg[1] - yg[0]])
        edges_x = np.r_[xg - 0.5 * step[0], xg[-1] + 0.5 * step[0]]
        edges_y = np.r_[yg - 0.5 * step[1], yg[-1] + 0.5 * step[1]]

        ref_hist = ref["ref_counts"] / (ref["ref_size"] * step.prod())
        z_ref = gaussian_filter(ref_hist, ref["pdf_bandwidth"] / step, mode="constant")

        h_mod = np.histogram2d(
            ev["probe_atoms"][:, 0],
            ev["probe_atoms"][:, 1],
            bins=[edges_x, edges_y],
            weights=ev["probe_weights"],
        )[0] / step.prod()
        z_mod = gaussian_filter(h_mod, ref["pdf_bandwidth"] / step, mode="constant")

        vmax = max(float(z_ref.max()), float(z_mod.max()), 1e-12)
        levels = vmax * np.array([0.012, 0.055, 0.12, 0.21, 0.32, 0.44, 0.56, 0.68, 0.80, 0.90, 1.001])
        top_max = max(float(z.sum(1).max() * step[1]) for z in (z_mod, z_ref)) * 1.08
        side_max = max(float(z.sum(0).max() * step[0]) for z in (z_mod, z_ref)) * 1.08

        for j, (z_f, cmap_name, label) in enumerate([(z_mod, "Oranges", "Learned"), (z_ref, "Blues", "Reference")]):
            left = 0.075 + 0.485 * j
            bottom, w_box, h_box = 0.11, 0.335, 0.585
            ax = _panel(fig, [left, bottom, w_box, h_box], nx=4 if np.ptp(xg) < 0.01 else 5, ny=5)
            ax.grid(False)
            cmap = mpl.colormaps[cmap_name]
            ax.contourf(
                xg, yg, z_f.T, levels=levels, antialiased=False,
                colors=[cmap(c) for c in np.linspace(0.22, 0.96, len(levels) - 1)],
            )
            ax.set(xlim=(xg[0], xg[-1]), ylim=(yg[0], yg[-1]), xlabel="$X_1$", ylabel="$X_2$")
            ax.ticklabel_format(style="plain", useOffset=False)
            ax.legend(
                loc="upper right", fontsize=9.8, frameon=True, framealpha=0.9,
                handles=[Patch(facecolor=cmap(0.55), label=label)],
            )

            top = fig.add_axes([left, bottom + h_box + 0.012, w_box, 0.138])
            side = fig.add_axes([left + w_box + 0.006, bottom, 0.068, h_box])
            for marg, sp in [(top, "bottom"), (side, "left")]:
                for k_sp, ln in marg.spines.items():
                    ln.set_visible(k_sp == sp)
                marg.set_xticks([])
                marg.set_yticks([])
            mx, my = z_f.sum(1) * step[1], z_f.sum(0) * step[0]
            top.fill_between(xg, 0, mx, color=cmap(0.50), alpha=0.26, lw=0)
            top.plot(xg, mx, c=cmap(0.72), lw=1.15)
            top.set(xlim=ax.get_xlim(), ylim=(0, top_max))
            side.fill_betweenx(yg, 0, my, color=cmap(0.50), alpha=0.26, lw=0)
            side.plot(my, yg, c=cmap(0.72), lw=1.15)
            side.set(xlim=(0, side_max), ylim=ax.get_ylim())

        fig.savefig(out_path, dpi=220, facecolor="white")
        fig.clear()


def plot_coefficients(ref: dict, ev: dict, meta_note: str, out_path: Path) -> None:
    """Render Figure 3: Effective Drift a(x) and Effective Diffusion b(x)."""
    x = ref["states"]
    d = x.shape[1]
    h = float(ref["h"])
    sq_h = math.sqrt(h)

    note = r"$a_i(x) = \mathbb{E}[\Delta X_i \mid X_t = x] / \Delta t$,   $b_i(x) = \mathrm{SD}(\Delta X_i \mid X_t = x) / \sqrt{\Delta t}$"
    if d > 1:
        fixed_str = ",\\; ".join(f"x_{j+1}={x[0, j]:.4g}" for j in range(1, d))
        note += f"   |   Fixed ${fixed_str}$"
    note += f"   |   {meta_note}"

    height = {1: 4.45, 2: 6.15, 5: 10.6}[d]
    width = 11.4

    with mpl.rc_context(STYLE):
        fig = _sheet(ref["title"], "3. Effective Drift & Diffusion", note, width, height)
        _legend_bar(fig, [
            Line2D([], [], color=BLUE, lw=2.3, ls="-", label="Reference"),
            Line2D([], [], color=ORANGE, lw=1.75, ls="--", label="Learned"),
        ], y_in_from_top=0.86)

        gap = 0.20 if d <= 2 else 0.16
        top_margin = 1.28
        bot_margin = 0.56
        ph = (height - top_margin - bot_margin - (d - 1) * gap) / d

        for j in range(d):
            bottom = (bot_margin + (d - 1 - j) * (ph + gap)) / height
            for col, (lbl, r_arr, m_arr, div) in enumerate([
                ("a", ref["ref_inc_mean"][:, j], ev["inc_mean"][:, j], h),
                ("b", ref["ref_inc_std"][:, j], ev["inc_std"][:, j], sq_h),
            ]):
                ax = _panel(fig, [0.088 + 0.492 * col, bottom, 0.392, ph / height], nx=6, ny=4)
                rv = r_arr / div
                mv = m_arr / div
                ax.plot(x[:, 0], rv, color=BLUE, lw=2.35, ls="-")
                ax.plot(x[:, 0], mv, color=ORANGE, lw=1.75, ls="--")

                all_y = np.concatenate([rv, mv])
                lo, hi = float(all_y.min()), float(all_y.max())
                mid = 0.5 * (lo + hi)
                if (hi - lo) < 1e-4 and abs(mid) < 1e-4:
                    y0_lim, y1_lim = -0.05, 0.05
                else:
                    rad = max(0.60 * (hi - lo), abs(mid) * 0.03, 1e-4)
                    y0_lim, y1_lim = mid - rad, mid + rad
                ax.set_ylim(y0_lim, y1_lim)
                ax.margins(x=0.025)

                denom = float(np.linalg.norm(rv))
                if denom > 1e-12:
                    badge = f"Rel. $L^2$ err = {100.0 * float(np.linalg.norm(mv - rv) / denom):.2f}%"
                else:
                    badge = f"RMSE = {float(np.sqrt(np.mean((mv - rv) ** 2))):.2e}"

                n_pts = len(rv)
                q_n = max(1, int(0.34 * n_pts))
                norm_r = (np.concatenate([rv[-q_n:], mv[-q_n:]]) - y0_lim) / max(y1_lim - y0_lim, 1e-12)
                norm_l = (np.concatenate([rv[:q_n], mv[:q_n]]) - y0_lim) / max(y1_lim - y0_lim, 1e-12)
                corners = [
                    (0.97, 0.93, "right", "top", float(1.0 - norm_r.max())),
                    (0.03, 0.93, "left", "top", float(1.0 - norm_l.max())),
                    (0.97, 0.07, "right", "bottom", float(norm_r.min())),
                    (0.03, 0.07, "left", "bottom", float(norm_l.min())),
                ]
                bx, by, bha, bva, _ = max(corners, key=lambda c: c[4] + (0.04 if (c[2] == "right" and c[3] == "top") else 0.0))
                ax.text(
                    bx, by, badge, transform=ax.transAxes, ha=bha, va=bva,
                    fontsize=8.8, color=INK,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#C5D2DC", alpha=0.92),
                )

                idx = f"_{j+1}" if d > 1 else ""
                ax.set_ylabel(f"${lbl}{idx}(x)$")
                if j == d - 1:
                    ax.set_xlabel("$X_1$" if d > 1 else "$X$")
                else:
                    ax.tick_params(labelbottom=False)
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)

        fig.savefig(out_path, dpi=220, facecolor="white")
        fig.clear()
