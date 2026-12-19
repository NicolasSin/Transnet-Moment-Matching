# 一维非高斯指数噪声过程

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
X_{t+\Delta t} = X_t + \mu X_t\,\Delta t + \sigma \sqrt{\Delta t}\,\eta_t, \qquad \eta_t \sim \mathrm{Exp}(1),\; \mu = -2.0,\; \sigma = 0.1.
```

强偏态单侧非高斯指数分布噪声驱动系统（偏度 $= 2$）。训练数据集由初值 $X_0 \sim \mathcal{U}(0.2, 0.9)$ 出发的 $H = 150,000$ 条轨迹（每条 $L = 100$ 步，$T_{\mathrm{train}} = 1.0, \Delta t = 0.01$）组成。长期演化从 $X_0 = 0.34$ 至 $T = 5.0$，在探针 $x = 0.34$ 处精确还原单侧硬边界与指数长尾。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 15,000,000 | 5,000,000 | `1000 -> 200` | `(1.78e-04, 1.00e+03, 2)` | 1.19 | 84.1% | 100.0% (`100,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | 2.422e-02 | 1.645e-02 | **3.032e-03** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | 3.584e-02 | 4.981e-03 | **1.068e-03** |
| 一步条件分布 $W_1$ 距离 | — | — | **1.456e-04** |
| 长期演化均值误差 $E_m$ | 1.886e-03 | 1.176e-03 | **7.630e-05** |
| 长期演化标准差误差 $E_s$ | 4.428e-04 | 2.674e-05 | **5.952e-05** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `1.427e-04` / `9.484e-05` |

### 单独复现本算例

```bash
python run_experiments.py --cases exp --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/exp/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/exp/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/exp/fig3_coefficients.png)
