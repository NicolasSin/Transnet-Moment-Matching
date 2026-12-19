# Closed-Form GTransNet Flow-Map Learning for Stochastic Dynamical Systems

Learn unknown stochastic differential equations (SDEs) directly from observed state-increment pairs $(X_t, \Delta Y_t)$ in raw physical coordinates using **frozen two-layer multi-scale GTransNet features** ($N_1 = 1000 \to N_2 = 200$), **three closed-form 5-fold cross-validated ridge regressions**, and **exact GPU Walker–Alias conditional rejection sampling**.

[中文说明](README_zh.md) · [Mathematical Method](METHOD.md) · [Metrics JSON](results/metrics.json) · [Summary CSV](results/summary.csv) · [License](LICENSE)

---

## Highlights

- **100% Closed-Form Linear Solves**: Zero iterative gradient descent, zero adversarial or score-matching training loops. All three stages solve convex ridge least-squares systems in double precision (`FP64`) via streaming Gram accumulation.
- **Unified Hyperparameter-Free Pipeline**: Every stage selects its ridge parameter ($\lambda_m^*, \lambda_v^*, \lambda_p^*$) automatically via 5-fold trajectory-block MSE cross-validation (`schur_kfold_cv`). All 14 benchmarks run through the exact same unbranched code in raw physical coordinates—no log-coordinate transforms, variance floors, or tail clipping.
- **Curse-of-Dimensionality Free**: Replaces $K^d$ spatial grids with an empirical standardized residual bank $\lbrace z_i \rbrace_{i=1}^{N_{\mathrm{bank}}} \subset \mathbb{R}^d$ and globally bounded GTransNet features $|\tilde{\psi}_{2,j}(u)| \le \sqrt{2/N_2}$, enabling exact $\mathcal{O}(1)$ Walker–Alias conditional rejection sampling across 1D, 2D, and 5D (including rank-deficient singular diffusions).

[![1D Double-Well Rollout up to T=500 (50,000 steps)](figures/well/fig1_rollout.png)](experiments/well/README.md)

---

## Repository Structure

```text
Transnet-Moment-Matching/
├── benchmarks.py          # 14 benchmark definitions, streaming generators, reference loaders
├── gtransnet_flowmap.py   # Core 3-stage GTransNet RidgeCV solver & GPU Walker-Alias sampler
├── plotting.py            # 3-figure diagnostic suite (rollout, conditional law, drift/diffusion)
├── run_experiments.py     # CLI benchmark runner exporting JSON/CSV metrics and figures
├── experiments/           # Bilingual per-benchmark pages (equations, tables, embedded figures)
├── figures/               # 42 high-resolution diagnostic figures (3 figures x 14 benchmarks)
├── reference_data/        # Ground-truth reference curves and conditional densities (.npz)
├── results/               # Complete quantitative metrics (metrics.json, summary.csv)
├── tests/                 # Automated mathematical & archive unit tests
├── METHOD.md              # Complete mathematical and algorithmic specification
└── requirements.txt       # Minimal Python dependencies (numpy, scipy, torch, matplotlib)
```

---

## Quickstart

Requires Python 3.10+ (`CUDA` GPU with 12 GB VRAM recommended for full $3 \times 10^8$-pair 2D/5D runs; CPU fallback is automatic).

```bash
pip install -r requirements.txt

# Run mathematical & archive verification tests (~5s)
python -m unittest discover -s tests -v

# Quick training & rollout verification on 1D OU and GBM (~30s on GPU)
python run_experiments.py --cases ou,gbm --overwrite

# Full reproduction of all 14 benchmarks (1.5M to 300M pairs per system)
python run_experiments.py --cases all --overwrite
```

---

## Benchmark Results vs. Published Baselines

Click any benchmark name below to open its dedicated page with the governing SDE equations, fitted hyperparameters, and all three diagnostic figures. We reproduce all 10 stochastic dynamical system classes (14 experiments total, $1.5 \times 10^6$ to $3 \times 10^8$ observation pairs) from **Liu, Chen, Xiu, & Zhang (2024)**, *"A Training-Free Conditional Diffusion Model for Learning Stochastic Dynamical Systems"* (arXiv:2410.03108v1), comparing directly against **cGAN** (Chen & Xiu, *J. Comput. Phys.*, 2024) and **Training-Free Diffusion** (Liu et al., 2024, Tables 1 & 2).

### Table 1: One-Step Effective Drift ($E_a$), Effective Diffusion ($E_b$), and Conditional $W_1$ (1D Systems)

All 7 scalar systems—including multiplicative `gbm` and heavy-tailed `log`—are learned directly in **raw physical coordinates**. Bold indicates the best result across methods (**14 / 14 wins** on $E_a$ and $E_b$).

| Benchmark | $M_{\mathrm{obs}}$ | $E_a$ (cGAN) | $E_a$ (Liu et al.) | **$E_a$ (Ours)** | $E_b$ (cGAN) | $E_b$ (Liu et al.) | **$E_b$ (Ours)** | 1-Step $W_1$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1D Ornstein–Uhlenbeck (`ou`)](experiments/ou/README.md) | 1.5M | 3.76e-2 | 2.03e-2 | **5.30e-3** | 3.49e-3 | 2.52e-3 | **5.47e-4** | 6.07e-5 |
| [1D Geometric Brownian Motion (`gbm`)](experiments/gbm/README.md) | 5.0M | 3.84e-2 | 1.31e-2 | **2.05e-3** | 3.08e-2 | 2.11e-2 | **8.28e-3** | 1.57e-3 |
| [1D Nonlinear Exp-Diffusion (`nonlinear`)](experiments/nonlinear/README.md) | 15.0M | 2.94e-2 | 2.07e-3 | **3.17e-4** | 1.42e-2 | 9.52e-3 | **1.05e-3** | 8.76e-5 |
| [1D Trigonometric SDE (`trig`)](experiments/trig/README.md) | 20.0M | 3.83e-2 | 2.45e-2 | **6.73e-3** | 3.81e-2 | 3.44e-3 | **1.05e-3** | 1.02e-4 |
| [1D Bistable Double-Well (`well`)](experiments/well/README.md) | 10.0M | 5.69e-2 | 1.30e-2 | **4.01e-3** | 1.83e-2 | 2.07e-3 | **6.04e-4** | 1.15e-4 |
| [1D Exponential-Noise (`exp`)](experiments/exp/README.md) | 15.0M | 2.42e-2 | 1.64e-2 | **3.03e-3** | 3.58e-2 | 4.98e-3 | **1.07e-3** | 1.46e-4 |
| [1D Lognormal-Noise (`log`)](experiments/log/README.md) | 20.0M | 6.77e-2 | 9.52e-3 | **4.75e-3** | 1.97e-2 | 2.07e-3 | **9.62e-4** | 2.30e-5 |

### Table 2: Long-Horizon Autoregressive Rollout Mean ($E_m$) and STD ($E_s$) Errors (1D & 2D Systems)

Evaluated at the exact Table-2 horizons $T$ of Liu et al. (2024) (`100,000` rollout paths; `50,000` paths over `50,000` steps for `well`). **100% trajectory survival** across all benchmarks.

| Benchmark | Dim | $M_{\mathrm{obs}}$ | Horizon $T$ | $E_m$ (cGAN) | $E_m$ (Liu et al.) | **$E_m$ (Ours)** | $E_s$ (cGAN) | $E_s$ (Liu et al.) | **$E_s$ (Ours)** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1D Ornstein–Uhlenbeck (`ou`)](experiments/ou/README.md) | 1 | 1.5M | 4.0 | **1.35e-3** | 3.68e-3 | 2.18e-3 | 7.32e-4 | 5.50e-4 | **3.15e-4** |
| [1D Geometric Brownian Motion (`gbm`)](experiments/gbm/README.md) | 1 | 5.0M | 1.0 | 1.04e-1 | 3.16e-2 | **2.67e-3** | 2.33e-1 | 8.92e-2 | **5.04e-2** |
| [1D Nonlinear Exp-Diffusion (`nonlinear`)](experiments/nonlinear/README.md) | 1 | 15.0M | 10.0 | 4.07e-3 | **1.89e-4** | 4.94e-4 | 4.34e-4 | 7.45e-4 | **4.29e-4** |
| [1D Trigonometric SDE (`trig`)](experiments/trig/README.md) | 1 | 20.0M | 10.0 | 6.67e-4 | **2.81e-4** | 5.12e-4 | 1.79e-3 | 2.22e-4 | **4.18e-5** |
| [1D Bistable Double-Well (`well`)](experiments/well/README.md) | 1 | 10.0M | 300.0 | 1.20e-1 | 1.80e-2 | **8.95e-3** | 2.51e-2 | 2.22e-3 | **4.81e-4** |
| [1D Exponential-Noise (`exp`)](experiments/exp/README.md) | 1 | 15.0M | 5.0 | 1.89e-3 | 1.18e-3 | **7.63e-5** | 4.43e-4 | **2.67e-5** | 5.95e-5 |
| [1D Lognormal-Noise (`log`)](experiments/log/README.md) | 1 | 20.0M | 5.0 | 9.21e-3 | **1.89e-4** | 2.20e-4 | 3.10e-3 | 7.45e-4 | **6.38e-4** |
| [2D Coupled OU (`ou2`)](experiments/ou2/README.md) | 2 | 35.0M | 5.0 | 3.81e-2 | **8.85e-3** | 1.58e-2 | 2.50e-2 | 5.15e-3 | **7.01e-4** |
| [2D Stochastic Oscillator (`osc`)](experiments/osc/README.md) | 2 | 300.0M | 6.5 | 1.78e-2 | 1.86e-3 | **1.36e-3** | 1.11e-2 | **3.73e-4** | 4.11e-4 |

[![2D Coupled OU One-Step Joint Conditional Law](figures/ou2/fig2_conditional.png)](experiments/ou2/README.md)

### Table 3: Five-Dimensional Coupled OU Process Across Diffusion Ranks $1 \dots 5$

Each 5D experiment trains on $M_{\mathrm{obs}} = 300,000,000$ transition pairs and rolls out `100,000` trajectories for `500` steps ($T = 5.0$), testing rank-deficient singular diffusions ($\mathrm{rank}(\Sigma_r) = r \in \lbrace 1,2,3,4 \rbrace$) as well as full-rank $\Sigma_5$.

| Benchmark | Rank | $M_{\mathrm{obs}}$ | $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Drift $E_a$ | Diffusion $E_b$ | 1-Step $5\times 5$ Cov Err | Terminal $5\times 5$ Cov Err ($T=5$) | Survival |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| [5D Coupled OU Rank-1 (`ou5_r1`)](experiments/ou5_r1/README.md) | 1 | 300.0M | `(3.16e-07, 1.78e-08, 0.005)` | 0.41% | 0.09% | **0.17%** | **0.58%** | 100% |
| [5D Coupled OU Rank-2 (`ou5_r2`)](experiments/ou5_r2/README.md) | 2 | 300.0M | `(1.78e-06, 1.00e-08, 0.005)` | 0.86% | 0.04% | **0.12%** | **0.89%** | 100% |
| [5D Coupled OU Rank-3 (`ou5_r3`)](experiments/ou5_r3/README.md) | 3 | 300.0M | `(3.16e-03, 1.00e-03, 0.005)` | 0.57% | 0.07% | **0.19%** | **0.97%** | 100% |
| [5D Coupled OU Rank-4 (`ou5_r4`)](experiments/ou5_r4/README.md) | 4 | 300.0M | `(5.62e-03, 1.00e+03, 0.005)` | 0.65% | 0.05% | **0.13%** | **1.38%** | 100% |
| [5D Coupled OU Rank-5 (`ou5_r5`)](experiments/ou5_r5/README.md) | 5 | 300.0M | `(3.16e-02, 1.00e+03, 2)` | 0.37% | 0.04% | **0.12%** | **0.21%** | 100% |

[![5D Rank-3 Coupled OU One-Step Conditional Covariance & Marginal](figures/ou5_r3/fig2_conditional.png)](experiments/ou5_r3/README.md)

---

## Complete Benchmark Showcase & Figure Index

| # | Benchmark Page | Dim | Figure 1: Long-Term Rollout | Figure 2: Conditional Law | Figure 3: Drift & Diffusion |
| --: | :--- | :-: | :---: | :---: | :---: |
| 1 | [1D Ornstein–Uhlenbeck Process (`ou`)](experiments/ou/README.md) | 1 | [Rollout](figures/ou/fig1_rollout.png) | [Conditional](figures/ou/fig2_conditional.png) | [Coefficients](figures/ou/fig3_coefficients.png) |
| 2 | [1D Geometric Brownian Motion (`gbm`)](experiments/gbm/README.md) | 1 | [Rollout](figures/gbm/fig1_rollout.png) | [Conditional](figures/gbm/fig2_conditional.png) | [Coefficients](figures/gbm/fig3_coefficients.png) |
| 3 | [1D Nonlinear Exponential-Diffusion SDE (`nonlinear`)](experiments/nonlinear/README.md) | 1 | [Rollout](figures/nonlinear/fig1_rollout.png) | [Conditional](figures/nonlinear/fig2_conditional.png) | [Coefficients](figures/nonlinear/fig3_coefficients.png) |
| 4 | [1D Trigonometric SDE (`trig`)](experiments/trig/README.md) | 1 | [Rollout](figures/trig/fig1_rollout.png) | [Conditional](figures/trig/fig2_conditional.png) | [Coefficients](figures/trig/fig3_coefficients.png) |
| 5 | [1D Bistable Double-Well SDE (`well`)](experiments/well/README.md) | 1 | [Rollout](figures/well/fig1_rollout.png) | [Conditional](figures/well/fig2_conditional.png) | [Coefficients](figures/well/fig3_coefficients.png) |
| 6 | [1D Exponential-Noise Process (`exp`)](experiments/exp/README.md) | 1 | [Rollout](figures/exp/fig1_rollout.png) | [Conditional](figures/exp/fig2_conditional.png) | [Coefficients](figures/exp/fig3_coefficients.png) |
| 7 | [1D Lognormal-Noise Process (`log`)](experiments/log/README.md) | 1 | [Rollout](figures/log/fig1_rollout.png) | [Conditional](figures/log/fig2_conditional.png) | [Coefficients](figures/log/fig3_coefficients.png) |
| 8 | [2D Coupled Ornstein–Uhlenbeck Process (`ou2`)](experiments/ou2/README.md) | 2 | [Rollout](figures/ou2/fig1_rollout.png) | [Conditional](figures/ou2/fig2_conditional.png) | [Coefficients](figures/ou2/fig3_coefficients.png) |
| 9 | [2D Stochastic Harmonic Oscillator (`osc`)](experiments/osc/README.md) | 2 | [Rollout](figures/osc/fig1_rollout.png) | [Conditional](figures/osc/fig2_conditional.png) | [Coefficients](figures/osc/fig3_coefficients.png) |
| 10 | [5D Coupled OU Rank-1 Diffusion (`ou5_r1`)](experiments/ou5_r1/README.md) | 5 | [Rollout](figures/ou5_r1/fig1_rollout.png) | [Conditional](figures/ou5_r1/fig2_conditional.png) | [Coefficients](figures/ou5_r1/fig3_coefficients.png) |
| 11 | [5D Coupled OU Rank-2 Diffusion (`ou5_r2`)](experiments/ou5_r2/README.md) | 5 | [Rollout](figures/ou5_r2/fig1_rollout.png) | [Conditional](figures/ou5_r2/fig2_conditional.png) | [Coefficients](figures/ou5_r2/fig3_coefficients.png) |
| 12 | [5D Coupled OU Rank-3 Diffusion (`ou5_r3`)](experiments/ou5_r3/README.md) | 5 | [Rollout](figures/ou5_r3/fig1_rollout.png) | [Conditional](figures/ou5_r3/fig2_conditional.png) | [Coefficients](figures/ou5_r3/fig3_coefficients.png) |
| 13 | [5D Coupled OU Rank-4 Diffusion (`ou5_r4`)](experiments/ou5_r4/README.md) | 5 | [Rollout](figures/ou5_r4/fig1_rollout.png) | [Conditional](figures/ou5_r4/fig2_conditional.png) | [Coefficients](figures/ou5_r4/fig3_coefficients.png) |
| 14 | [5D Coupled OU Rank-5 Diffusion (`ou5_r5`)](experiments/ou5_r5/README.md) | 5 | [Rollout](figures/ou5_r5/fig1_rollout.png) | [Conditional](figures/ou5_r5/fig2_conditional.png) | [Coefficients](figures/ou5_r5/fig3_coefficients.png) |
