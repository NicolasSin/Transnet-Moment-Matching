# 1D Bistable Double-Well Potential SDE

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
dX_t = (X_t - X_t^3)\,dt + \sigma\,dW_t, \qquad \sigma = 0.5.
```

Training dataset consists of $H = 100,000$ short trajectories of length $L = 100$ ($T_{\mathrm{train}} = 1.0, \Delta t = 0.01$) with initial states $X_0 \sim \mathcal{U}(-2.5, 2.5)$. Autoregressive rollout simulates `50,000` paths from $X_0 = 1.5$ over `50,000` steps up to $T = 500.0$ (500x longer than training trajectories, capturing inter-well hopping between $x = \pm 1$; Table-2 comparison at $T = 300.0$). Conditional probe is $x = 1.5$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 10,000,000 | 5,000,000 | `1000 -> 200` | `(5.62e-09, 1.00e+03, 2)` | 1.25 | 79.9% | 100.0% (`50,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | 5.690e-02 | 1.298e-02 | **4.013e-03** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | 1.827e-02 | 2.070e-03 | **6.045e-04** |
| One-Step Conditional $W_1$ | — | — | **1.146e-04** |
| Long-Horizon Rollout Mean Error $E_m$ | 1.204e-01 | 1.799e-02 | **8.949e-03** |
| Long-Horizon Rollout STD Error $E_s$ | 2.508e-02 | 2.218e-03 | **4.809e-04** |
| Full-Curve Mean / STD RMSE | — | — | `1.509e-02` / `1.787e-03` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases well --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/well/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/well/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/well/fig3_coefficients.png)
