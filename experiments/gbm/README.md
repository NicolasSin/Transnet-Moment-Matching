# 1D Geometric Brownian Motion (Raw Physical Coordinates)

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
dX_t = \mu X_t\,dt + \sigma X_t\,dW_t, \qquad \mu = 2.0,\; \sigma = 1.0.
```

Training dataset consists of $H = 100,000$ trajectories of length $L = 50$ ($T_{\mathrm{train}} = 0.5, \Delta t = 0.01$) with initial states $X_0 \sim \mathcal{U}(0, 2.0)$. Fitted and rolled out directly in raw physical coordinates $(X_t, \Delta X_t)$ without any logarithmic coordinate transform. Rollout starts from $X_0 = 0.5$ up to $T = 1.0$; conditional density probe is $x = 5.0$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 5,000,000 | 5,000,000 | `1000 -> 200` | `(3.16e+01, 5.62e-09, 0.005)` | 14.54 | 7.0% | 100.0% (`100,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | 3.836e-02 | 1.308e-02 | **2.047e-03** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | 3.082e-02 | 2.109e-02 | **8.281e-03** |
| One-Step Conditional $W_1$ | — | — | **1.572e-03** |
| Long-Horizon Rollout Mean Error $E_m$ | 1.039e-01 | 3.160e-02 | **2.670e-03** |
| Long-Horizon Rollout STD Error $E_s$ | 2.327e-01 | 8.917e-02 | **5.043e-02** |
| Full-Curve Mean / STD RMSE | — | — | `1.464e-03` / `2.425e-02` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases gbm --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/gbm/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/gbm/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/gbm/fig3_coefficients.png)
