# 一维三角函数漂移与扩散 SDE

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
dX_t = \sin(2\pi X_t)\,dt + \sigma \cos(2\pi X_t)\,dW_t, \qquad \sigma = 0.5.
```

训练数据集由初值 $X_0 \sim \mathcal{U}(0.35, 0.70)$ 出发的 $H = 200,000$ 条轨迹（每条 $L = 100$ 步，$T_{\mathrm{train}} = 1.0, \Delta t = 0.01$）组成。长期演化从 $X_0 = 0.6$ 递推 `1,000` 步至 $T = 10.0$，一步条件分布探针取 $x = 0.5$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 20,000,000 | 4,000,000 | `1000 -> 200` | `(5.62e-06, 1.78e-07, 0.005)` | 16.71 | 6.2% | 100.0% (`100,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | 3.832e-02 | 2.454e-02 | **6.725e-03** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | 3.815e-02 | 3.435e-03 | **1.053e-03** |
| 一步条件分布 $W_1$ 距离 | — | — | **1.023e-04** |
| 长期演化均值误差 $E_m$ | 6.672e-04 | 2.813e-04 | **5.124e-04** |
| 长期演化标准差误差 $E_s$ | 1.792e-03 | 2.218e-04 | **4.178e-05** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `6.477e-04` / `1.895e-04` |

### 单独复现本算例

```bash
python run_experiments.py --cases trig --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/trig/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/trig/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/trig/fig3_coefficients.png)
