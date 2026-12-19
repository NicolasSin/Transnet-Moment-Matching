# 一维双稳态双井势 SDE

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
dX_t = (X_t - X_t^3)\,dt + \sigma\,dW_t, \qquad \sigma = 0.5.
```

训练数据集由初值 $X_0 \sim \mathcal{U}(-2.5, 2.5)$ 出发的 $H = 100,000$ 条短轨迹（每条 $L = 100$ 步，$T_{\mathrm{train}} = 1.0, \Delta t = 0.01$）组成。自回归长期预测从 $X_0 = 1.5$ 模拟 `50,000` 条路径共 `50,000` 步至 $T = 500.0$（为训练轨迹时长的 500 倍，完整捕捉 $x = \pm 1$ 双势井间随机跃迁；原论文 Table 2 在 $T = 300.0$ 评估），探针取 $x = 1.5$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 10,000,000 | 5,000,000 | `1000 -> 200` | `(5.62e-09, 1.00e+03, 2)` | 1.25 | 79.9% | 100.0% (`50,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | 5.690e-02 | 1.298e-02 | **4.013e-03** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | 1.827e-02 | 2.070e-03 | **6.045e-04** |
| 一步条件分布 $W_1$ 距离 | — | — | **1.146e-04** |
| 长期演化均值误差 $E_m$ | 1.204e-01 | 1.799e-02 | **8.949e-03** |
| 长期演化标准差误差 $E_s$ | 2.508e-02 | 2.218e-03 | **4.809e-04** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `1.509e-02` / `1.787e-03` |

### 单独复现本算例

```bash
python run_experiments.py --cases well --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/well/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/well/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/well/fig3_coefficients.png)
