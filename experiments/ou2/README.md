# 2D Coupled Ornstein–Uhlenbeck Process

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
dX_t = B X_t\,dt + \Sigma\,dW_t, \qquad B = \begin{pmatrix} -1 & -0.5 \\ -1 & -1 \end{pmatrix}, \quad \Sigma = \begin{pmatrix} 1 & 0 \\ 0 & 0.5 \end{pmatrix}.
```

Training dataset consists of $H = 350,000$ trajectories of length $L = 100$ ($M_{\mathrm{obs}} = 35,000,000, \Delta t = 0.01$) with initial states $X_0 \sim \mathcal{U}((-4, 4) \times (-3, 3))$. Rollout starts from $X_0 = (0.3, 0.4)$ up to $T = 5.0$; joint 2D conditional density probe is $x = (0, 0)$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 2 | 35,000,000 | 4,375,000 | `1000 -> 200` | `(9.78e-01, 1.00e+03, 2)` | 1.19 | 83.9% | 100.0% (`100,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | — | — | **2.798e-03** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | — | — | **5.952e-04** |
| Long-Horizon Rollout Mean Error $E_m$ ($T=5$) | 3.809e-02 | 8.854e-03 | **1.582e-02** |
| Long-Horizon Rollout STD Error $E_s$ ($T=5$) | 2.499e-02 | 5.151e-03 | **7.014e-04** |
| Full-Curve Mean / STD RMSE | — | — | `9.509e-03` / `1.833e-03` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases ou2 --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/ou2/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/ou2/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/ou2/fig3_coefficients.png)
