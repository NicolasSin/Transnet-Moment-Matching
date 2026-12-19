# Closed-Form Three-Stage GTransNet Flow-Map Learning

This document gives the complete mathematical formulation and numerical algorithm implemented in [gtransnet_flowmap.py](gtransnet_flowmap.py). Every benchmark runs through the exact same unbranched pipeline in raw physical coordinates $(X_t, \Delta Y_t)$, without coordinate transforms, variance floors, residual clipping, or iterative gradient descent.

[Back to Main README](README.md) · [中文说明](README_zh.md) · [Metrics JSON](results/metrics.json) · [Summary CSV](results/summary.csv)

---

## 1. Problem Formulation

Consider an unknown time-homogeneous $d$-dimensional stochastic dynamical system observed at discrete time step $\Delta t > 0$. From $M$ observed state-increment pairs

$$
\mathcal{D}_{\mathrm{obs}} = \lbrace (X_i, \Delta Y_i) \rbrace_{i=1}^M, \qquad X_i \in \mathbb{R}^d, \quad \Delta Y_i = X_{i+\Delta t} - X_i \in \mathbb{R}^d,
$$

partitioned into 5 disjoint trajectory blocks (folds $k \in \lbrace 0, 1, 2, 3, 4 \rbrace$) so that entire trajectories belong to a single fold, our goal is to learn a generative one-step stochastic flow map $\widehat{F}_{\Delta t}(x, \omega)$ approximating the conditional transition law $\Delta Y \mid X_t = x$ and to simulate long-horizon trajectories auto-regressively via $X_{n+1} = X_n + \widehat{F}_{\Delta t}(X_n, \omega_n)$.

---

## 2. Frozen Two-Layer Multi-Scale GTransNet Representation

First, compute empirical coordinate-wise standardization statistics $(m, s) \in \mathbb{R}^d \times \mathbb{R}_{>0}^d$ on the observed states and map any physical state $x \in \mathbb{R}^d$ to standardized coordinates:

$$
u = (x - m) \oslash s \in \mathbb{R}^d.
$$

Following Generalized Transferable Neural Networks (GTransNet; Cheng, Ju, Qiao, & Zhang, 2026, arXiv:2604.03020), we construct a frozen two-hidden-layer feature map with widths $N_1 = 1000 \to N_2 = 200$:

**Layer 1 (Multi-Scale Spherical Hyperplanes).** Draw $N_1$ unit directions $A = [a_1, \dots, a_{N_1}] \in \mathbb{R}^{d \times N_1}$ uniformly on the unit sphere $\mathbb{S}^{d-1}$ and symmetric offsets $r \sim \mathcal{U}[-1, 1]^{N_1}$. Calibrate the projection radius $R = \max(Q_{0.99}(|u^\top a|), 1)$ on standardized states so hyperplanes span the active data cloud in any dimension $d$, and partition the $N_1$ neurons into four equal blocks with multi-scale shape parameters $\gamma_m \in \lbrace 0.5, 1.0, 2.0, 4.0 \rbrace$:

$$
h_1(u) = \tanh\big(\gamma \odot (u^\top A + R r^\top)\big) \in (-1, 1)^{N_1}.
$$

**Layer 2 (Variance-Controlled Composition and Globally Bounded Output).** Draw zero-bias Gaussian weights $W_2 \in \mathbb{R}^{N_1 \times N_2}$ with i.i.d. entries $\mathcal{N}(0, \delta / N_1)$, $\delta = 0.5$, and scale the output by $\alpha = \sqrt{2 / N_2}$:

$$
\tilde{\psi}_2(u) = \alpha \tanh\big(h_1(u) W_2\big) \in [-\alpha, \alpha]^{N_2}, \qquad \alpha = \sqrt{\frac{2}{N_2}}.
$$

Because $|\tilde{\psi}_{2,j}(u)| \le \alpha$ holds globally for all $u \in \mathbb{R}^d$, the representation simultaneously provides two-layer multi-scale nonlinear expressivity, an $\mathcal{O}(N_2^2)$ linear system size independent of $N_1$, and an exact state-independent rejection-sampling envelope.

---

## 3. Three Closed-Form 5-Fold `RidgeCV` Solves

Each stage solves a penalized multi-output least-squares problem in double precision (`FP64`):

$$
\widehat{W}(\lambda) = \arg\min_{W} \left\lbrace \frac{1}{M} \lVert \Phi W - Y \rVert_F^2 + \lambda \lVert P^{1/2} W \rVert_F^2 \right\rbrace = \left(\frac{1}{M}\Phi^\top \Phi + \lambda P\right)^{-1} \left(\frac{1}{M}\Phi^\top Y\right),
$$

where the intercept column is always unpenalized ($P_{00} = 0$). Using the 5 trajectory-disjoint fold Gram matrices $G^{(k)} = (\Phi^{(k)})^\top \Phi^{(k)}$ and right-hand sides $Z^{(k)} = (\Phi^{(k)})^\top Y^{(k)}$, exact 5-fold validation MSE across the entire candidate $\lambda$ grid is evaluated via a single Schur-complement eigendecomposition per fold (`schur_kfold_cv`), followed by a direct linear solve on the full dataset at the optimal penalty.

### Stage 1: Conditional Drift $\hat{\mu}(x) \approx \mathbb{E}[\Delta Y \mid X_t = x]$

- **Features**: $\phi_\mu(x) = [1, u, \tilde{\psi}_2(u)] \in \mathbb{R}^{1 + d + N_2}$, with diagonal penalty weights $P_\mu = \mathrm{diag}(0, 10^{-5} I_d, I_{N_2})$.
- **Target**: Raw increment $\Delta Y_i \in \mathbb{R}^d$.
- **Penalty selection**: Coordinate-wise 5-fold validation MSE minimizer $\lambda_{m,r}^* \in [10^{-9}, 10^3]$ (49 log-spaced grid points).
- **Fitted residuals**: $e_i = \Delta Y_i - \hat{\mu}(X_i) \in \mathbb{R}^d$.

### Stage 2: Conditional Variance $\hat{v}(x) \approx \mathbb{E}[e^{\odot 2} \mid X_t = x]$

- **Features**: $\phi_v(x) = [1, u, u^{\odot 2}, \tilde{\psi}_2(u)] \in \mathbb{R}^{1 + 2d + N_2}$, with diagonal penalty weights $P_v = \mathrm{diag}(0, 10^{-5} I_{2d}, I_{N_2})$. Including $u^{\odot 2}$ naturally captures state-proportional diffusion variance $\mathrm{Var}(\Delta Y \mid x) \propto x^2$ directly in raw physical coordinates.
- **Target**: Squared residuals $e_i^{\odot 2} \in \mathbb{R}_{\ge 0}^d$.
- **Penalty selection**: Coordinate-wise 5-fold validation MSE minimizer $\lambda_{v,r}^* \in [10^{-9}, 10^3]$ (49 log-spaced grid points).
- **Standardized empirical residuals**: Set $\hat{s}(x) = \sqrt{\max(\hat{v}(x), 0)}$ and compute componentwise standardized residuals

$$
z_{i,r} = \frac{e_{i,r}}{\hat{s}_r(X_i)} \quad \text{for } \hat{s}_r(X_i) > 0, \qquad z_{i,r} = 0 \quad \text{for } \hat{s}_r(X_i) = 0.
$$

### Stage 3: Conditional Residual Distribution $z \mid X_t = x$

Instead of discretizing $[-R, R]^d$ into $K^d$ spatial cells, we retain an empirical standardized residual bank $\lbrace (X_i, z_i) \rbrace_{i=1}^{N_{\mathrm{bank}}}$ directly in $\mathbb{R}^d$ (keeping all $M$ pairs when $M \le 4\times 10^6$, or uniform striding when $M > 4\times 10^6$).

- **Features**: Purely bounded basis $\phi_p(x) = [1, \tilde{\psi}_2(u)] \in \mathbb{R}^{1 + N_2}$, with $P_p = \mathrm{diag}(0, I_{N_2})$.
- **Cross-validation targets**: $M_Z = 64$ bounded random Fourier characteristic test functions of the standardized residual,

$$
\psi_Z(z) = \sqrt{\frac{2}{M_Z}} \cos\left(\frac{1}{\sqrt{d}} z^\top A_Z + b_Z\right) \in \mathbb{R}^{M_Z}, \qquad (A_Z)_{rc} \sim \mathcal{N}(0, 1), \quad (b_Z)_c \sim \mathcal{U}[0, 2\pi).
$$

- **Penalty selection**: 5-fold validation MSE minimizer $\lambda_p^* \in [0.005, 2.0]$ (15 log-spaced grid points) minimizing total validation MSE summed across all $M_Z$ test functions.

---

## 4. Exact Global-Envelope Walker–Alias Conditional Rejection Sampling

For any test observable $g(z)$, the Stage-3 ridge estimator of $\mathbb{E}[g(z) \mid X_t = x]$ induces explicit kernel weights over the empirical residual bank $\lbrace z_i \rbrace_{i=1}^{N_{\mathrm{bank}}}$:

$$
\tilde{w}_i(x) = q(x)^\top \phi_p(X_i), \qquad q(x) = \frac{1}{N_{\mathrm{bank}}} G_{p,\lambda_p^*}^{-1} \phi_p(x), \qquad G_{p,\lambda_p^*} = \frac{1}{M}\Phi_p^\top \Phi_p + \lambda_p^* P_p.
$$

Rectifying and normalizing nonnegative scores yields the discrete conditional probability law

$$
p_i(x) = \frac{w_i(x)}{\sum_{j=1}^{N_{\mathrm{bank}}} w_j(x)}, \qquad w_i(x) = \max\big(q(x)^\top \phi_p(X_i), 0\big),
$$

and the one-step physical state transition

$$
X_{t+\Delta t} = x + \hat{\mu}(x) + \hat{s}(x) \odot z_I, \qquad I \sim p(x).
$$

### Exact $\mathcal{O}(1)$ Proposal via Global State-Independent Upper Envelope

Define the dual bank rows $B_i = G_{p,\lambda_p^*}^{-1} \phi_p(X_i) = [B_{i,0}, B_{i,1}, \dots, B_{i,N_2}]^\top$ so that $\tilde{w}_i(x) = \frac{1}{N_{\mathrm{bank}}} \phi_p(x)^\top B_i$. Because $\phi_p(x) = [1, \tilde{\psi}_2(u)]$ satisfies $|\tilde{\psi}_{2,j}(u)| \le \alpha = \sqrt{2/N_2}$ for **every** $x \in \mathbb{R}^d$, Hölder's inequality gives a strict state-independent upper bound:

$$
w_i(x) \le \overline{w}_i := \frac{1}{N_{\mathrm{bank}}}\left(|B_{i,0}| + \alpha \sum_{j=1}^{N_2} |B_{i,j}|\right), \qquad \forall x \in \mathbb{R}^d.
$$

We precompute $\overline{w}_i$ once after fitting and construct **Walker's Alias Table** over $\lbrace 1, \dots, N_{\mathrm{bank}} \rbrace$ with proposal probabilities $\pi_i = \overline{w}_i / \overline{W}$, where $\overline{W} = \sum_{i=1}^{N_{\mathrm{bank}}} \overline{w}_i$:

1. **Vectorized Woodbury Query**: Given a batch of current states $x$, evaluate $q(x)$ in $\mathcal{O}(N_2)$ operations via the Schur-complement low-rank Woodbury representation of $G_{p,\lambda_p^*}^{-1}$.
2. **$\mathcal{O}(1)$ Alias Proposal**: Draw candidate index $I \sim \pi$ in $\mathcal{O}(1)$ time from the GPU alias table and draw $U \sim \mathcal{U}(0, 1)$.
3. **Exact Acceptance Test**: Evaluate $q(x)^\top \phi_p(X_I)$ using cached FP32 bank features $\tilde{\psi}_2(X_I)$ and accept $I$ if $q(x)^\top \phi_p(X_I) > U\,\overline{w}_I$. Accepted indices follow $p(x)$ **exactly**, with expected acceptance probability $\big(\sum_i w_i(x)\big)/\overline{W} \approx 1/\overline{W}$.

---

## 5. Evaluation Metrics

Following Section 4.5 of Liu, Chen, Xiu, & Zhang (2024, arXiv:2410.03108v1):

- **Effective Drift and Diffusion Relative $L^2$ Errors ($E_a, E_b$)**: Evaluated deterministically on the reference state grid $\lbrace x_g \rbrace$ (zero Monte-Carlo error) by summing exact conditional weights $p_i(x_g)$:

$$
\hat{a}(x) = \frac{\mathbb{E}[\Delta X \mid X_t = x]}{\Delta t}, \quad \hat{b}(x) = \frac{\mathrm{SD}(\Delta X \mid X_t = x)}{\sqrt{\Delta t}}, \quad E_a = \frac{\lVert \hat{a} - a \rVert_F}{\lVert a \rVert_F}, \quad E_b = \frac{\lVert \hat{b} - b \rVert_F}{\lVert b \rVert_F}.
$$

- **One-Step Conditional $W_1$**: 1D Wasserstein-1 distance at the probe state $x_{\mathrm{probe}}$ between the learned discrete law and the exact one-step transition density.
- **Long-Horizon Rollout Mean and STD Errors ($E_m, E_s$)**: Euclidean norm of the ensemble mean and coordinate-wise standard deviation errors at evaluation horizon $T$:

$$
E_m = \lVert \widehat{\mathbb{E}}[X_T] - \mathbb{E}[X_T] \rVert_2, \qquad E_s = \lVert \widehat{\mathrm{SD}}(X_T) - \mathrm{SD}(X_T) \rVert_2.
$$

- **5D Covariance Relative Errors (`cov1_rel`, `covT_rel`)**: Relative Frobenius norm error $\lVert \widehat{\Sigma} - \Sigma_{\mathrm{ref}} \rVert_F / \lVert \Sigma_{\mathrm{ref}} \rVert_F$ of the $5 \times 5$ conditional covariance after one step ($\Delta t = 0.01$) and at terminal rollout horizon $T = 5.0$ (`500` steps).
