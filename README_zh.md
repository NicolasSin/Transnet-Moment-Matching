# 基于双层多尺度 GTransNet 与闭式岭最小二乘的随机动力系统流映射学习

从离散观测对 $(X_t, \Delta Y_t)$ 直接在**原始物理坐标**下学习未知随机微分方程（SDE）的一步随机流映射（Stochastic Flow Map）：采用**冻结双层多尺度 GTransNet 特征**（$N_1 = 1000 \to N_2 = 200$）、**三次闭式 5 折交叉验证岭回归**，以及**全局精确上包络 GPU Walker–Alias 条件拒绝抽样**。

[English README](README.md) · [数学方法说明 (METHOD.md)](METHOD.md) · [完整指标 JSON](results/metrics.json) · [汇总表 CSV](results/summary.csv) · [开源许可](LICENSE)

---

## 核心特性

- **100% 闭式线性求解（免梯度训练）**：无需反向传播、对抗训练或分数匹配迭代，三个阶段均通过双精度（`FP64`）流式 Gram 矩阵累加直接求得全局闭式解。
- **全自动选参、零人工补丁**：三个阶段统一采用教科书标准的**有限网格 5-fold 轨迹分块 MSE `RidgeCV`** 自动选出 $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$。全部 14 组实验运行完全相同的无分支代码，均在原始物理坐标下直接建模（无人工对数坐标变换、无方差截断下界、无残差裁剪）。
- **彻底打破维数灾难**：无需在 $[-R, R]^d$ 上划分 $K^d$ 空间网格，直接以经验标准化残差集合 $\lbrace z_i \rbrace_{i=1}^{N_{\mathrm{bank}}} \subset \mathbb{R}^d$ 作为支撑点；利用输出层全局有界性 $|\tilde{\psi}_{2,j}(u)| \le \sqrt{2/N_2}$ 构造与状态无关的全局精确上包络，在 1D、2D 和 5D（含秩亏奇异扩散系统）上实现 $\mathcal{O}(1)$ 提案的精确条件拒绝抽样。

[![一维双井势 T=500（50,000 步）长期演化对比](figures/well/fig1_rollout.png)](experiments/well/README_zh.md)

---

## 仓库目录结构

```text
Transnet-Moment-Matching/
├── benchmarks.py          # 14 组基准算例定义、流式轨迹块生成器与参考真值加载
├── gtransnet_flowmap.py   # 核心三阶段 GTransNet RidgeCV 求解器与 GPU Walker-Alias 采样器
├── plotting.py            # 三联诊断大图绘制（长期演化、单步条件分布、有效漂移与扩散）
├── run_experiments.py     # 命令行一键实验入口（输出 JSON/CSV 指标与全套图片）
├── experiments/           # 14 组算例独立中英文详情页（含 SDE 方程、参数表与同页内嵌 3 张大图）
├── figures/               # 42 张高清诊断大图（14 组算例 x 每组 3 张图）
├── reference_data/        # 纯真值参考曲线与条件分布数据 (.npz)
├── results/               # 14 组实验完整定量结果 (metrics.json, summary.csv)
├── tests/                 # 自动化数学性质与归档完整性单元测试
├── METHOD.md              # 完整数学推导与算法细节
└── requirements.txt       # 最小 Python 依赖列表
```

---

## 快速运行

需 Python 3.10+（完整复现 3 亿样本对的 2D/5D 实验建议使用 12 GB 显存以上的 CUDA GPU；无 GPU 时自动切换至 CPU）：

```bash
pip install -r requirements.txt

# 运行数学性质与结果完整性单元测试（约 5 秒）
python -m unittest discover -s tests -v

# 快速验证一维 OU 与几何布朗运动（GPU 约 30 秒）
python run_experiments.py --cases ou,gbm --overwrite

# 完整复现全部 14 组基准实验（每组 150 万至 3 亿样本对）
python run_experiments.py --cases all --overwrite
```

---

## 实验结果与论文基线对比

点击下表中任意算例名称即可打开对应的**中文详情专页**（查看精确 SDE 方程、自动选定的正则化参数以及同页内嵌展示的三张诊断大图）。我们在完全相同的样本量（$1.5\times 10^6$ 至 $3\times 10^8$ 对观测样本）下复现了 **Liu, Chen, Xiu, & Zhang (2024)**, *"A Training-Free Conditional Diffusion Model for Learning Stochastic Dynamical Systems"* (arXiv:2410.03108v1) 中的全部 10 类随机动力系统（共 14 组实验），并与 **cGAN** (Chen & Xiu, *J. Comput. Phys.*, 2024) 及 **Training-Free Diffusion** (Liu et al., 2024, Tables 1 & 2) 直接对比。

### 表 1：单步有效漂移 ($E_a$)、有效扩散 ($E_b$) 与条件 $W_1$ 误差（1D 算例）

全部 7 组一维系统（含乘性噪声 `gbm` 与重尾对数正态 `log`）均在**原始物理坐标**下直接拟合，$E_a$ 与 $E_b$ 共 **14 / 14 项指标全面最优**。

| 算例（点击查看详情与三联图） | 样本对 $M_{\mathrm{obs}}$ | $E_a$ (cGAN) | $E_a$ (Liu et al.) | **$E_a$ (本文)** | $E_b$ (cGAN) | $E_b$ (Liu et al.) | **$E_b$ (本文)** | 单步 $W_1$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [一维 Ornstein–Uhlenbeck (`ou`)](experiments/ou/README_zh.md) | 1.5M | 3.76e-2 | 2.03e-2 | **5.30e-3** | 3.49e-3 | 2.52e-3 | **5.47e-4** | 6.07e-5 |
| [一维几何布朗运动 (`gbm`)](experiments/gbm/README_zh.md) | 5.0M | 3.84e-2 | 1.31e-2 | **2.05e-3** | 3.08e-2 | 2.11e-2 | **8.28e-3** | 1.57e-3 |
| [一维指数扩散非线性 SDE (`nonlinear`)](experiments/nonlinear/README_zh.md) | 15.0M | 2.94e-2 | 2.07e-3 | **3.17e-4** | 1.42e-2 | 9.52e-3 | **1.05e-3** | 8.76e-5 |
| [一维三角函数 SDE (`trig`)](experiments/trig/README_zh.md) | 20.0M | 3.83e-2 | 2.45e-2 | **6.73e-3** | 3.81e-2 | 3.44e-3 | **1.05e-3** | 1.02e-4 |
| [一维双稳态双井势 SDE (`well`)](experiments/well/README_zh.md) | 10.0M | 5.69e-2 | 1.30e-2 | **4.01e-3** | 1.83e-2 | 2.07e-3 | **6.04e-4** | 1.15e-4 |
| [一维指数分布噪声 (`exp`)](experiments/exp/README_zh.md) | 15.0M | 2.42e-2 | 1.64e-2 | **3.03e-3** | 3.58e-2 | 4.98e-3 | **1.07e-3** | 1.46e-4 |
| [一维对数正态噪声 (`log`)](experiments/log/README_zh.md) | 20.0M | 6.77e-2 | 9.52e-3 | **4.75e-3** | 1.97e-2 | 2.07e-3 | **9.62e-4** | 2.30e-5 |

### 表 2：长期自回归 Rollout 均值误差 ($E_m$) 与标准差误差 ($E_s$)（1D & 2D 算例）

按 Liu et al. (2024) Table 2 的评估时刻 $T$ 计算（`100,000` 条路径；`well` 为 `50,000` 条路径递推 `50,000` 步），所有算例路径存活率均为 **100%**。

| 算例（点击查看详情与三联图） | 维度 | $M_{\mathrm{obs}}$ | 评估时刻 $T$ | $E_m$ (cGAN) | $E_m$ (Liu et al.) | **$E_m$ (本文)** | $E_s$ (cGAN) | $E_s$ (Liu et al.) | **$E_s$ (本文)** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [一维 Ornstein–Uhlenbeck (`ou`)](experiments/ou/README_zh.md) | 1 | 1.5M | 4.0 | **1.35e-3** | 3.68e-3 | 2.18e-3 | 7.32e-4 | 5.50e-4 | **3.15e-4** |
| [一维几何布朗运动 (`gbm`)](experiments/gbm/README_zh.md) | 1 | 5.0M | 1.0 | 1.04e-1 | 3.16e-2 | **2.67e-3** | 2.33e-1 | 8.92e-2 | **5.04e-2** |
| [一维指数扩散非线性 SDE (`nonlinear`)](experiments/nonlinear/README_zh.md) | 1 | 15.0M | 10.0 | 4.07e-3 | **1.89e-4** | 4.94e-4 | 4.34e-4 | 7.45e-4 | **4.29e-4** |
| [一维三角函数 SDE (`trig`)](experiments/trig/README_zh.md) | 1 | 20.0M | 10.0 | 6.67e-4 | **2.81e-4** | 5.12e-4 | 1.79e-3 | 2.22e-4 | **4.18e-5** |
| [一维双稳态双井势 SDE (`well`)](experiments/well/README_zh.md) | 1 | 10.0M | 300.0 | 1.20e-1 | 1.80e-2 | **8.95e-3** | 2.51e-2 | 2.22e-3 | **4.81e-4** |
| [一维指数分布噪声 (`exp`)](experiments/exp/README_zh.md) | 1 | 15.0M | 5.0 | 1.89e-3 | 1.18e-3 | **7.63e-5** | 4.43e-4 | **2.67e-5** | 5.95e-5 |
| [一维对数正态噪声 (`log`)](experiments/log/README_zh.md) | 1 | 20.0M | 5.0 | 9.21e-3 | **1.89e-4** | 2.20e-4 | 3.10e-3 | 7.45e-4 | **6.38e-4** |
| [二维耦合 OU 过程 (`ou2`)](experiments/ou2/README_zh.md) | 2 | 35.0M | 5.0 | 3.81e-2 | **8.85e-3** | 1.58e-2 | 2.50e-2 | 5.15e-3 | **7.01e-4** |
| [二维随机简谐振子 (`osc`)](experiments/osc/README_zh.md) | 2 | 300.0M | 6.5 | 1.78e-2 | 1.86e-3 | **1.36e-3** | 1.11e-2 | **3.73e-4** | 4.11e-4 |

[![二维耦合 OU 过程一步联合条件分布](figures/ou2/fig2_conditional.png)](experiments/ou2/README_zh.md)

### 表 3：五维耦合 OU 过程（扩散矩阵秩 $\mathrm{rank}(\Sigma_r) = 1 \dots 5$）

每组实验使用 $M_{\mathrm{obs}} = 300,000,000$ 对样本，并进行 `100,000` 条路径、`500` 步（$T = 5.0$）长期演化，涵盖秩 1–4 退化奇异扩散与秩 5 满秩耦合扩散。

| 算例（点击查看详情与三联图） | 扩散秩 | $M_{\mathrm{obs}}$ | $(\lambda_m^*, \lambda_v^*, \lambda_p^*)$ | 漂移误差 $E_a$ | 扩散误差 $E_b$ | 单步 $5\times 5$ 协方差误差 | 终点 $5\times 5$ 协方差误差 ($T=5$) | 存活率 |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| [五维耦合 OU 秩 1 (`ou5_r1`)](experiments/ou5_r1/README_zh.md) | 1 | 300.0M | `(3.16e-07, 1.78e-08, 0.005)` | 0.41% | 0.09% | **0.17%** | **0.58%** | 100% |
| [五维耦合 OU 秩 2 (`ou5_r2`)](experiments/ou5_r2/README_zh.md) | 2 | 300.0M | `(1.78e-06, 1.00e-08, 0.005)` | 0.86% | 0.04% | **0.12%** | **0.89%** | 100% |
| [五维耦合 OU 秩 3 (`ou5_r3`)](experiments/ou5_r3/README_zh.md) | 3 | 300.0M | `(3.16e-03, 1.00e-03, 0.005)` | 0.57% | 0.07% | **0.19%** | **0.97%** | 100% |
| [五维耦合 OU 秩 4 (`ou5_r4`)](experiments/ou5_r4/README_zh.md) | 4 | 300.0M | `(5.62e-03, 1.00e+03, 0.005)` | 0.65% | 0.05% | **0.13%** | **1.38%** | 100% |
| [五维耦合 OU 秩 5 (`ou5_r5`)](experiments/ou5_r5/README_zh.md) | 5 | 300.0M | `(3.16e-02, 1.00e+03, 2)` | 0.37% | 0.04% | **0.12%** | **0.21%** | 100% |

[![五维耦合 OU（Rank-3）一步条件协方差与边缘密度](figures/ou5_r3/fig2_conditional.png)](experiments/ou5_r3/README_zh.md)

---

## 全部 14 组算例详情页与诊断图导航

| # | 算例详情页（内嵌方程与 3 张大图） | 维度 | 图 1：长期演化 Rollout | 图 2：单步条件分布 | 图 3：有效漂移与扩散 |
| --: | :--- | :-: | :---: | :---: | :---: |
| 1 | [一维 Ornstein–Uhlenbeck 过程 (`ou`)](experiments/ou/README_zh.md) | 1 | [Rollout](figures/ou/fig1_rollout.png) | [Conditional](figures/ou/fig2_conditional.png) | [Coefficients](figures/ou/fig3_coefficients.png) |
| 2 | [一维几何布朗运动 (`gbm`)](experiments/gbm/README_zh.md) | 1 | [Rollout](figures/gbm/fig1_rollout.png) | [Conditional](figures/gbm/fig2_conditional.png) | [Coefficients](figures/gbm/fig3_coefficients.png) |
| 3 | [一维指数扩散非线性 SDE (`nonlinear`)](experiments/nonlinear/README_zh.md) | 1 | [Rollout](figures/nonlinear/fig1_rollout.png) | [Conditional](figures/nonlinear/fig2_conditional.png) | [Coefficients](figures/nonlinear/fig3_coefficients.png) |
| 4 | [一维三角函数 SDE (`trig`)](experiments/trig/README_zh.md) | 1 | [Rollout](figures/trig/fig1_rollout.png) | [Conditional](figures/trig/fig2_conditional.png) | [Coefficients](figures/trig/fig3_coefficients.png) |
| 5 | [一维双稳态双井势 SDE (`well`)](experiments/well/README_zh.md) | 1 | [Rollout](figures/well/fig1_rollout.png) | [Conditional](figures/well/fig2_conditional.png) | [Coefficients](figures/well/fig3_coefficients.png) |
| 6 | [一维指数分布噪声过程 (`exp`)](experiments/exp/README_zh.md) | 1 | [Rollout](figures/exp/fig1_rollout.png) | [Conditional](figures/exp/fig2_conditional.png) | [Coefficients](figures/exp/fig3_coefficients.png) |
| 7 | [一维对数正态噪声过程 (`log`)](experiments/log/README_zh.md) | 1 | [Rollout](figures/log/fig1_rollout.png) | [Conditional](figures/log/fig2_conditional.png) | [Coefficients](figures/log/fig3_coefficients.png) |
| 8 | [二维耦合 Ornstein–Uhlenbeck 过程 (`ou2`)](experiments/ou2/README_zh.md) | 2 | [Rollout](figures/ou2/fig1_rollout.png) | [Conditional](figures/ou2/fig2_conditional.png) | [Coefficients](figures/ou2/fig3_coefficients.png) |
| 9 | [二维随机简谐振子 (`osc`)](experiments/osc/README_zh.md) | 2 | [Rollout](figures/osc/fig1_rollout.png) | [Conditional](figures/osc/fig2_conditional.png) | [Coefficients](figures/osc/fig3_coefficients.png) |
| 10 | [五维耦合 OU 秩 1 扩散 (`ou5_r1`)](experiments/ou5_r1/README_zh.md) | 5 | [Rollout](figures/ou5_r1/fig1_rollout.png) | [Conditional](figures/ou5_r1/fig2_conditional.png) | [Coefficients](figures/ou5_r1/fig3_coefficients.png) |
| 11 | [五维耦合 OU 秩 2 扩散 (`ou5_r2`)](experiments/ou5_r2/README_zh.md) | 5 | [Rollout](figures/ou5_r2/fig1_rollout.png) | [Conditional](figures/ou5_r2/fig2_conditional.png) | [Coefficients](figures/ou5_r2/fig3_coefficients.png) |
| 12 | [五维耦合 OU 秩 3 扩散 (`ou5_r3`)](experiments/ou5_r3/README_zh.md) | 5 | [Rollout](figures/ou5_r3/fig1_rollout.png) | [Conditional](figures/ou5_r3/fig2_conditional.png) | [Coefficients](figures/ou5_r3/fig3_coefficients.png) |
| 13 | [五维耦合 OU 秩 4 扩散 (`ou5_r4`)](experiments/ou5_r4/README_zh.md) | 5 | [Rollout](figures/ou5_r4/fig1_rollout.png) | [Conditional](figures/ou5_r4/fig2_conditional.png) | [Coefficients](figures/ou5_r4/fig3_coefficients.png) |
| 14 | [五维耦合 OU 秩 5 扩散 (`ou5_r5`)](experiments/ou5_r5/README_zh.md) | 5 | [Rollout](figures/ou5_r5/fig1_rollout.png) | [Conditional](figures/ou5_r5/fig2_conditional.png) | [Coefficients](figures/ou5_r5/fig3_coefficients.png) |
