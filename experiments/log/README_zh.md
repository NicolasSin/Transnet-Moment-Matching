# 一维非高斯对数正态噪声过程（原始物理坐标）

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
X_{t+\Delta t} = m^{\Delta t} X_t^{1-\theta \Delta t} \eta_t^{\sigma\sqrt{\Delta t}}, \qquad \eta_t \sim \mathrm{Lognormal}(0, 1),\; m = e^{-1/2},\; \theta = 1.0,\; \sigma = 0.3.
```

乘性对数正态噪声系统，全程直接在原始物理坐标 $(X_t, \Delta X_t)$ 下盲学，不使用对数坐标变换。训练数据集由初值 $X_0 \sim \mathcal{U}(0.1, 2.0)$ 出发的 $H = 200,000$ 条轨迹（每条 $L = 100$ 步，$T_{\mathrm{train}} = 1.0, \Delta t = 0.01$）组成。长期演化从 $X_0 = 0.4$ 至 $T = 5.0$，探针取 $x = 0.4$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 20,000,000 | 4,000,000 | `1000 -> 200` | `(1.78e-06, 1.78e-08, 2)` | 1.21 | 82.3% | 100.0% (`100,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | 6.765e-02 | 9.521e-03 | **4.753e-03** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | 1.965e-02 | 2.072e-03 | **9.620e-04** |
| 一步条件分布 $W_1$ 距离 | — | — | **2.303e-05** |
| 长期演化均值误差 $E_m$ | 9.205e-03 | 1.891e-04 | **2.201e-04** |
| 长期演化标准差误差 $E_s$ | 3.096e-03 | 7.454e-04 | **6.383e-04** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `4.167e-04` / `3.961e-04` |

### 单独复现本算例

```bash
python run_experiments.py --cases log --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/log/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/log/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/log/fig3_coefficients.png)
