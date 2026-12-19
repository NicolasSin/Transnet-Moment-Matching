# 二维随机简谐振子

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
dX_t = B X_t\,dt + \Sigma\,dW_t, \qquad B = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}, \quad \Sigma = \begin{pmatrix} 0 & 0 \\ 0 & 0.1 \end{pmatrix}.
```

退化秩 1 噪声仅驱动无阻尼简谐振子的第二个坐标。训练数据集由初值 $X_0 \sim \mathcal{U}((-1.5, 1.5)^2)$ 出发的 $H = 3,000,000$ 条轨迹（每条 $L = 100$ 步，共 $M_{\mathrm{obs}} = 300,000,000$ 对样本，$\Delta t = 0.01$）组成。长期演化从 $X_0 = (0.3, 0.4)$ 递推 `650` 步至 $T = 6.5$，二维探针取 $x = (-0.5, -0.5)$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 2 | 300,000,000 | 4,000,000 | `1000 -> 200` | `(7.81e-03, 1.00e+03, 2)` | 1.23 | 81.4% | 100.0% (`100,000` 条路径) |

| 评估指标 | cGAN (Chen & Xiu, 2024) | Training-Free Diffusion (Liu et al., 2024) | **本文方法 (GTransNet 闭式解)** |
| :--- | ---: | ---: | ---: |
| 有效漂移相对 $L^2$ 误差 $E_a$ | — | — | **4.410e-04** |
| 有效扩散相对 $L^2$ 误差 $E_b$ | — | — | **2.614e-04** |
| 长期演化均值误差 $E_m$ ($T=6.5$) | 1.783e-02 | 1.863e-03 | **1.360e-03** |
| 长期演化标准差误差 $E_s$ ($T=6.5$) | 1.112e-02 | 3.731e-04 | **4.112e-04** |
| 全时间段均值 / 标准差曲线 RMSE | — | — | `4.768e-04` / `3.938e-04` |

### 单独复现本算例

```bash
python run_experiments.py --cases osc --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/osc/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/osc/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/osc/fig3_coefficients.png)
