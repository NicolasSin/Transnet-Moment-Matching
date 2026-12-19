# 1D Nonlinear Exponential-Diffusion SDE

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
dX_t = -\mu X_t\,dt + \sigma e^{-X_t^2}\,dW_t, \qquad \mu = 5.0,\; \sigma = 0.5.
```

Training dataset consists of $H = 150,000$ trajectories of length $L = 100$ ($T_{\mathrm{train}} = 1.0, \Delta t = 0.01$) with initial states $X_0 \sim \mathcal{U}(-1.0, 1.0)$. Rollout starts from $X_0 = -0.4$ up to $T = 10.0$ (`1,000` steps); conditional density probe is $x = -0.3$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 15,000,000 | 5,000,000 | `1000 -> 200` | `(3.16e+00, 5.62e-07, 2)` | 1.17 | 85.6% | 100.0% (`100,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | 2.941e-02 | 2.072e-03 | **3.171e-04** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | 1.420e-02 | 9.521e-03 | **1.045e-03** |
| One-Step Conditional $W_1$ | — | — | **8.765e-05** |
| Long-Horizon Rollout Mean Error $E_m$ | 4.066e-03 | 1.891e-04 | **4.940e-04** |
| Long-Horizon Rollout STD Error $E_s$ | 4.336e-04 | 7.454e-04 | **4.286e-04** |
| Full-Curve Mean / STD RMSE | — | — | `5.000e-04` / `3.972e-04` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases nonlinear --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/nonlinear/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/nonlinear/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/nonlinear/fig3_coefficients.png)
