# 二维耦合 Ornstein–Uhlenbeck 过程

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
dX_t = B X_t\,dt + \Sigma\,dW_t, \qquad B = \begin{pmatrix} -1 & -0.5 \\ -1 & -1 \end{pmatrix}, \quad \Sigma = \begin{pmatrix} 1 & 0 \\ 0 & 0.5 \end{pmatrix}.
```

训练数据集由初值 $X_0 \sim \mathcal{U}((-4, 4) \times (-3, 3))$ 出发的 $H = 350,000$ 条轨迹（每条 $L = 100$ 步，共 $M_{\mathrm{obs}} = 35,000,000$ 对样本，$\Delta t = 0.01$）组成。长期演化从 $X_0 = (0.3, 0.4)$ 至 $T = 5.0$，二维联合条件分布探针取 $x = (0, 0)$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 2 | 35,000,000 | 4,375,000 | `1000 -> 200` | `(9.78e-01, 1.00e+03, 2)` | 1.19 | 83.9% | 100.0% (`100,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | — | — | **2.798e-03** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | — | — | **5.952e-04** |
| 长期演化均值误差 $E_m$ ($T=5$) | 3.809e-02 | 8.854e-03 | **1.582e-02** |
| 长期演化标准差误差 $E_s$ ($T=5$) | 2.499e-02 | 5.151e-03 | **7.014e-04** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `9.509e-03` / `1.833e-03` |

### 单独复现本算例

```bash
python run_experiments.py --cases ou2 --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/ou2/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/ou2/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/ou2/fig3_coefficients.png)
