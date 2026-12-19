# 一维几何布朗运动（原始物理坐标）

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
dX_t = \mu X_t\,dt + \sigma X_t\,dW_t, \qquad \mu = 2.0,\; \sigma = 1.0.
```

训练数据集由初值 $X_0 \sim \mathcal{U}(0, 2.0)$ 出发的 $H = 100,000$ 条轨迹（每条 $L = 50$ 步，$T_{\mathrm{train}} = 0.5, \Delta t = 0.01$）组成。全程直接在原始物理坐标 $(X_t, \Delta X_t)$ 下拟合与采样，不使用任何对数坐标变换。长期演化从 $X_0 = 0.5$ 至 $T = 1.0$，一步条件分布探针取 $x = 5.0$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 1 | 5,000,000 | 5,000,000 | `1000 -> 200` | `(3.16e+01, 5.62e-09, 0.005)` | 14.54 | 7.0% | 100.0% (`100,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | 3.836e-02 | 1.308e-02 | **2.047e-03** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | 3.082e-02 | 2.109e-02 | **8.281e-03** |
| 一步条件分布 $W_1$ 距离 | — | — | **1.572e-03** |
| 长期演化均值误差 $E_m$ | 1.039e-01 | 3.160e-02 | **2.670e-03** |
| 长期演化标准差误差 $E_s$ | 2.327e-01 | 8.917e-02 | **5.043e-02** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `1.464e-03` / `2.425e-02` |

### 单独复现本算例

```bash
python run_experiments.py --cases gbm --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/gbm/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/gbm/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/gbm/fig3_coefficients.png)
