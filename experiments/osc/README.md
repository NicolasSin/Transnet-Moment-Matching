# 2D Stochastic Harmonic Oscillator

[All Benchmarks](../../README.md) · [Mathematical Method](../../METHOD.md) · [中文说明](README_zh.md) · [Metrics JSON](../../results/metrics.json)

```math
dX_t = B X_t\,dt + \Sigma\,dW_t, \qquad B = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}, \quad \Sigma = \begin{pmatrix} 0 & 0 \\ 0 & 0.1 \end{pmatrix}.
```

Degenerate rank-1 noise driving only the second coordinate of an undamped harmonic oscillator. Training dataset consists of $H = 3,000,000$ trajectories of length $L = 100$ ($M_{\mathrm{obs}} = 300,000,000, \Delta t = 0.01$) with initial states $X_0 \sim \mathcal{U}((-1.5, 1.5)^2)$. Rollout starts from $X_0 = (0.3, 0.4)$ up to $T = 6.5$ (`650` steps); joint conditional probe is $x = (-0.5, -0.5)$.

## Fitted Model & Quantitative Results

| Dim $d$ | Training Pairs $M_{\mathrm{obs}}$ | Residual Bank $N_{\mathrm{bank}}$ | GTransNet | Selected $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | Envelope $\overline{W}$ | Acceptance | Rollout Survival |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 2 | 300,000,000 | 4,000,000 | `1000 -> 200` | `(7.81e-03, 1.00e+03, 2)` | 1.23 | 81.4% | 100.0% (`100,000` paths) |

| Metric | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **GTransNet Closed-Form (Ours)** |
| :--- | ---: | ---: | ---: |
| Effective Drift Rel. $L^2$ Error $E_a$ | — | — | **4.410e-04** |
| Effective Diffusion Rel. $L^2$ Error $E_b$ | — | — | **2.614e-04** |
| Long-Horizon Rollout Mean Error $E_m$ ($T=6.5$) | 1.783e-02 | 1.863e-03 | **1.360e-03** |
| Long-Horizon Rollout STD Error $E_s$ ($T=6.5$) | 1.112e-02 | 3.731e-04 | **4.112e-04** |
| Full-Curve Mean / STD RMSE | — | — | `4.768e-04` / `3.938e-04` |

### Reproduce This Benchmark

```bash
python run_experiments.py --cases osc --overwrite
```

---

## Diagnostic Figures

### 1. Long-Term Autoregressive Rollout

![Long-Term Rollout](../../figures/osc/fig1_rollout.png)

### 2. One-Step Conditional Distribution

![One-Step Conditional Distribution](../../figures/osc/fig2_conditional.png)

### 3. Effective Drift and Diffusion Coefficients

![Effective Drift and Diffusion](../../figures/osc/fig3_coefficients.png)
