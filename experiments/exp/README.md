# 1D Exponential-Noise Process

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
X_{t+\Delta t} = X_t + \mu X_t\,\Delta t + \sigma \sqrt{\Delta t}\,\eta_t, \qquad \eta_t \sim \mathrm{Exp}(1),\; \mu = -2.0,\; \sigma = 0.1.
```

Strongly skewed one-sided non-Gaussian innovations ($\mathrm{skewness} = 2$). Training dataset consists of $H = 150,000$ trajectories of length $L = 100$ ($T_{\mathrm{train}} = 1.0, \Delta t = 0.01$) with $X_0 \sim \mathcal{U}(0.2, 0.9)$. Rollout starts from $X_0 = 0.34$ up to $T = 5.0$, capturing the sharp support boundary and exponential tail at probe $x = 0.34$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 15,000,000 | 5,000,000 | `1000 -> 200` | `(1.78e-04, 1.00e+03, 2)` | 1.19 | 84.1% | 100.0% (`100,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | 2.422e-02 | 1.645e-02 | **3.032e-03** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | 3.584e-02 | 4.981e-03 | **1.068e-03** |
| One-Step Conditional $W_1$ | — | — | **1.456e-04** |
| Long-Horizon Rollout Mean Error $E_m$ | 1.886e-03 | 1.176e-03 | **7.630e-05** |
| Long-Horizon Rollout STD Error $E_s$ | 4.428e-04 | 2.674e-05 | **5.952e-05** |
| Full-Curve Mean / STD RMSE | — | — | `1.427e-04` / `9.484e-05` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases exp --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/exp/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/exp/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/exp/fig3_coefficients.png)
