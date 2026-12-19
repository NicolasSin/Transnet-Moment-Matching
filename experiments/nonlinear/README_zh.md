# 一维指数型非线性扩散 SDE

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
dX_t = -\mu X_t\,dt + \sigma e^{-X_t^2}\,dW_t, \qquad \mu = 5.0,\; \sigma = 0.5.
```

训练数据集由初值 $X_0 \sim \mathcal{U}(-1.0, 1.0)$ 出发的 $H = 150,000$ 条轨迹（每条 $L = 100$ 步，$T_{\mathrm{train}} = 1.0, \Delta t = 0.01$）组成。长期演化从 $X_0 = -0.4$ 递推 `1,000` 步至 $T = 10.0$，一步条件分布探针取 $x = -0.3$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 15,000,000 | 5,000,000 | `1000 -> 200` | `(3.16e+00, 5.62e-07, 2)` | 1.17 | 85.6% | 100.0% (`100,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | 2.941e-02 | 2.072e-03 | **3.171e-04** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | 1.420e-02 | 9.521e-03 | **1.045e-03** |
| 一步条件分布 $W_1$ 距离 | — | — | **8.765e-05** |
| 长期演化均值误差 $E_m$ | 4.066e-03 | 1.891e-04 | **4.940e-04** |
| 长期演化标准差误差 $E_s$ | 4.336e-04 | 7.454e-04 | **4.286e-04** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `5.000e-04` / `3.972e-04` |

### 单独复现本算例

```bash
python run_experiments.py --cases nonlinear --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/nonlinear/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/nonlinear/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/nonlinear/fig3_coefficients.png)
