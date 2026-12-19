# 1D Lognormal-Noise Process (Raw Physical Coordinates)

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
X_{t+\Delta t} = m^{\Delta t} X_t^{1-\theta \Delta t} \eta_t^{\sigma\sqrt{\Delta t}}, \qquad \eta_t \sim \mathrm{Lognormal}(0, 1),\; m = e^{-1/2},\; \theta = 1.0,\; \sigma = 0.3.
```

Multiplicative lognormal transition learned directly in raw physical coordinates $(X_t, \Delta X_t)$ without logarithmic transformation. Training dataset consists of $H = 200,000$ trajectories of length $L = 100$ ($T_{\mathrm{train}} = 1.0, \Delta t = 0.01$) with $X_0 \sim \mathcal{U}(0.1, 2.0)$. Rollout starts from $X_0 = 0.4$ up to $T = 5.0$; conditional probe is $x = 0.4$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 20,000,000 | 4,000,000 | `1000 -> 200` | `(1.78e-06, 1.78e-08, 2)` | 1.21 | 82.3% | 100.0% (`100,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | 6.765e-02 | 9.521e-03 | **4.753e-03** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | 1.965e-02 | 2.072e-03 | **9.620e-04** |
| One-Step Conditional $W_1$ | — | — | **2.303e-05** |
| Long-Horizon Rollout Mean Error $E_m$ | 9.205e-03 | 1.891e-04 | **2.201e-04** |
| Long-Horizon Rollout STD Error $E_s$ | 3.096e-03 | 7.454e-04 | **6.383e-04** |
| Full-Curve Mean / STD RMSE | — | — | `4.167e-04` / `3.961e-04` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases log --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/log/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/log/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/log/fig3_coefficients.png)
