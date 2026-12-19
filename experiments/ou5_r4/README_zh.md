# 五维耦合 Ornstein–Uhlenbeck 过程（秩 4 扩散矩阵）

[返回中文主页](../../README_zh.md) · [数学方法说明](../../METHOD.md) · [English](README.md) · [完整指标 JSON](../../results/metrics.json)

```math
dX_t = B X_t\,dt + \Sigma_4\,dW_t, \qquad B = \begin{pmatrix} 0.2 & 1.0 & 0.2 & 0.4 & 0.2 \\ -1.0 & 0.0 & 0.2 & 0.8 & -1.0 \\ 0.2 & 0.2 & -0.8 & -1.2 & 0.2 \\ -0.6 & 0.0 & 1.2 & -0.2 & 0.6 \\ 0.2 & 0.2 & 0.6 & 0.4 & 0.0 \end{pmatrix}, \qquad \Sigma_4 = \begin{pmatrix} 0.7 & 0 & -0.4 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 \\ 0.1 & 0 & 0.6 & 0.2 & -0.1 \\ 0 & 0 & 0.1 & -0.6 & 0.2 \\ 0 & 0 & 0 & 0.3 & 0.8 \end{pmatrix}.
```

具有退化奇异秩 4 扩散（$\mathrm{rank}(\Sigma_4) = 4$）的五维耦合随机微分方程。训练数据集由初值 $X_0 \sim \mathcal{U}((-1, 1)^5)$ 出发的 $H = 3,000,000$ 条轨迹（每条 $L = 100$ 步，共 $M_{\mathrm{obs}} = 300,000,000$ 对样本，$\Delta t = 0.01$）组成。自回归长期预测从 $X_0 = (0.3, -0.2, -0.7, 0.5, 0.6)$ 模拟 `100,000` 条路径递推 `500` 步至 $T = 5.0$。

## 拟合参数与定量结果

| 维度 $d$ | 训练样本对 $M_{\mathrm{obs}}$ | 经验残差库 $N_{\mathrm{bank}}$ | GTransNet 结构 | 自动选定 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 包络总和 $\overline{W}$ | 拒绝抽样接受率 | 长期演化存活率 |
| :---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| 5 | 300,000,000 | 4,000,000 | `1000 -> 200` | `(5.62e-03, 1.00e+03, 0.005)` | 43.68 | 3.4% | 100.0% (`100,000` 条路径) |

| 有效漂移误差 $E_a$ | 有效扩散误差 $E_b$ | 一步 $5\times 5$ 协方差相对误差 | 终点 $5\times 5$ 协方差相对误差 ($T=5$) | 终点均值误差 $E_m$ | 终点标准差误差 $E_s$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **0.65%** | **0.05%** | **0.13%** | **1.38%** | 3.790e-02 | 2.936e-02 |

### 单独复现本算例

```bash
python run_experiments.py --cases ou5_r4 --overwrite
```

---

## 诊断大图

### 1. 长期自回归演化 (Long-Term Rollout)

![长期演化 Rollout](../../figures/ou5_r4/fig1_rollout.png)

### 2. 一步条件分布 (One-Step Conditional Distribution)

![一步条件分布](../../figures/ou5_r4/fig2_conditional.png)

### 3. 有效漂移与扩散系数 (Effective Drift & Diffusion)

![有效漂移与扩散系数](../../figures/ou5_r4/fig3_coefficients.png)
