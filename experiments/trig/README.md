# 1D Trigonometric Drift and Diffusion SDE

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
dX_t = \sin(2\pi X_t)\,dt + \sigma \cos(2\pi X_t)\,dW_t, \qquad \sigma = 0.5.
```

Training dataset consists of $H = 200,000$ trajectories of length $L = 100$ ($T_{\mathrm{train}} = 1.0, \Delta t = 0.01$) with initial states $X_0 \sim \mathcal{U}(0.35, 0.70)$. Rollout starts from $X_0 = 0.6$ up to $T = 10.0$ (`1,000` steps); conditional density probe is $x = 0.5$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 20,000,000 | 4,000,000 | `1000 -> 200` | `(5.62e-06, 1.78e-07, 0.005)` | 16.71 | 6.2% | 100.0% (`100,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | 3.832e-02 | 2.454e-02 | **6.725e-03** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | 3.815e-02 | 3.435e-03 | **1.053e-03** |
| One-Step Conditional $W_1$ | — | — | **1.023e-04** |
| Long-Horizon Rollout Mean Error $E_m$ | 6.672e-04 | 2.813e-04 | **5.124e-04** |
| Long-Horizon Rollout STD Error $E_s$ | 1.792e-03 | 2.218e-04 | **4.178e-05** |
| Full-Curve Mean / STD RMSE | — | — | `6.477e-04` / `1.895e-04` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases trig --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/trig/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/trig/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/trig/fig3_coefficients.png)
