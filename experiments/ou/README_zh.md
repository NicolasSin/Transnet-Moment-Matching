# 一维 Ornstein–Uhlenbeck 过程

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t, \qquad \theta = 1.0,\; \mu = 1.2,\; \sigma = 0.3.
```

训练数据集由初值 $X_0 \sim \mathcal{U}(0, 2.5)$ 出发的 $H = 15,000$ 条短轨迹（每条 $L = 100$ 步，$T_{\mathrm{train}} = 1.0, \Delta t = 0.01$）组成。自回归长期预测从 $X_0 = 1.5$ 演化至 $T = 5.0$（原论文 Table 2 在 $T = 4.0$ 处评估），一步条件分布探针位置为 $x = 1.5$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 1,500,000 | 1,500,000 | `1000 -> 200` | `(1.78e+01, 1.00e+03, 2)` | 1.24 | 80.9% | 100.0% (`100,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | 3.762e-02 | 2.026e-02 | **5.300e-03** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | 3.491e-03 | 2.522e-03 | **5.471e-04** |
| 一步条件分布 $W_1$ 距离 | — | — | **6.070e-05** |
| 长期演化均值误差 $E_m$ | 1.354e-03 | 3.682e-03 | **2.181e-03** |
| 长期演化标准差误差 $E_s$ | 7.319e-04 | 5.497e-04 | **3.148e-04** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `2.194e-03` / `4.447e-04` |

### 单独复现本算例

```bash
python run_experiments.py --cases ou --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/ou/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/ou/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/ou/fig3_coefficients.png)
