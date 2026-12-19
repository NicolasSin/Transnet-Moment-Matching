# 1D Ornstein–Uhlenbeck Process

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t, \qquad \theta = 1.0,\; \mu = 1.2,\; \sigma = 0.3.
```

Training dataset consists of $H = 15,000$ trajectories of length $L = 100$ ($T_{\mathrm{train}} = 1.0, \Delta t = 0.01$) with initial states $X_0 \sim \mathcal{U}(0, 2.5)$. Autoregressive rollout starts from $X_0 = 1.5$ up to $T = 5.0$ (Table-2 comparison evaluated at $T = 4.0$), with conditional density probe at $x = 1.5$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 1,500,000 | 1,500,000 | `1000 -> 200` | `(1.78e+01, 1.00e+03, 2)` | 1.24 | 80.9% | 100.0% (`100,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | 3.762e-02 | 2.026e-02 | **5.300e-03** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | 3.491e-03 | 2.522e-03 | **5.471e-04** |
| One-Step Conditional $W_1$ | — | — | **6.070e-05** |
| Long-Horizon Rollout Mean Error $E_m$ | 1.354e-03 | 3.682e-03 | **2.181e-03** |
| Long-Horizon Rollout STD Error $E_s$ | 7.319e-04 | 5.497e-04 | **3.148e-04** |
| Full-Curve Mean / STD RMSE | — | — | `2.194e-03` / `4.447e-04` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases ou --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/ou/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/ou/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/ou/fig3_coefficients.png)
