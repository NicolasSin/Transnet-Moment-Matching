# 5D Coupled Ornstein–Uhlenbeck Process (Rank-3 Diffusion)

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
dX_t = B X_t\,dt + \Sigma_3\,dW_t, \qquad B = \begin{pmatrix} 0.2 & 1.0 & 0.2 & 0.4 & 0.2 \\ -1.0 & 0.0 & 0.2 & 0.8 & -1.0 \\ 0.2 & 0.2 & -0.8 & -1.2 & 0.2 \\ -0.6 & 0.0 & 1.2 & -0.2 & 0.6 \\ 0.2 & 0.2 & 0.6 & 0.4 & 0.0 \end{pmatrix}, \qquad \Sigma_3 = \begin{pmatrix} 0.8 & 0.2 & 0 & 0 & 0 \\ -0.4 & 0.6 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0.7 & 0 \\ 0 & 0 & 0 & 0 & 0 \end{pmatrix}.
```

Five-dimensional coupled linear SDE with singular rank-3 diffusion ($\mathrm{rank}(\Sigma_3) = 3$). Training dataset consists of $H = 3,000,000$ trajectories of length $L = 100$ ($M_{\mathrm{obs}} = 300,000,000, \Delta t = 0.01$) with initial states $X_0 \sim \mathcal{U}((-1, 1)^5)$. Autoregressive rollout simulates `100,000` trajectories from $X_0 = (0.3, -0.2, -0.7, 0.5, 0.6)$ up to $T = 5.0$ (`500` steps).

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 5 | 300,000,000 | 4,000,000 | `1000 -> 200` | `(3.16e-03, 1.00e-03, 0.005)` | 42.63 | 3.3% | 100.0% (`100,000` paths) |

| Effective Drift Error $E_a$ | Effective Diffusion Error $E_b$ | 1-Step $5\times 5$ Cov Rel. Error | Terminal $5\times 5$ Cov Rel. Error ($T=5$) | Rollout $E_m$ | Rollout $E_s$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **0.57%** | **0.07%** | **0.19%** | **0.97%** | 1.360e-02 | 1.124e-02 |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases ou5_r3 --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/ou5_r3/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/ou5_r3/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/ou5_r3/fig3_coefficients.png)
