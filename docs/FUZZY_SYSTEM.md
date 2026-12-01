# Type-1 Mamdani Fuzzy Adaptive Scaling System

This document explains the design, membership functions, 81-rule base, defuzzification pipeline, and closed-loop disturbance physics of `src/control/fuzzy_adaptive.py` and `experiments/run_fuzzy_adaptive.py`.

---

## 1. Why Fuzzy Adaptation on Top of Static Scaling?

Static scaling (`ScalingLaw`) accurately transfers nominal $1.0\times$ gains to any geometrically similar airframe ($0.5\times$–$5.0\times$), eliminating 75% of offline PSO tuning effort. However, fixed gains cannot respond to **online operational changes** that alter plant physics mid-flight:
1. **Unmodeled Payload ($\Delta m > 0$):** Increases mass and inertia while motor ceiling and hover feedforward remain fixed at $m_{\text{nom}}$, causing steady-state altitude droop and sluggishness.
2. **LiPo Battery Voltage Sag ($B < 1$):** Drops effective thrust efficiency $\eta(B) \propto V^2$ down to $\sim 0.74$ at 20% charge, reducing loop gain and creating hover thrust deficit.
3. **Wind Turbulence ($W > 0$):** Injects continuous time-varying 3-D forces and rotational gust torques (especially destabilizing for micro quadrotors whose angular gust acceleration scales as $g/l \propto m^{-1/3}$).

The Type-1 Mamdani fuzzy supervisor sits directly on top of the static scaled gains $\mathbf{K}_0 = [K_{p0}, K_{i0}, K_{d0}]$ and computes real-time multiplicative gain factors $(\alpha_p, \alpha_i, \alpha_d) \in [0.5, 2.0]$ at every simulation step.

---

## 2. Input & Output Membership Functions

### Boundary-Complete Input MFs
To avoid membership collapse at extreme operating points (e.g., full battery $B = 1.0$ or zero error $E = 0.0$), boundary linguistic sets use smooth one-sided Gaussian shoulders (`ShoulderMF`), while interior sets use symmetric Gaussians (`GaussianMF`):

| Input Variable | Domain | Low / Left Shoulder | Interior Gaussian | High / Right Shoulder |
| :--- | :---: | :--- | :--- | :--- |
| **Payload ($\Delta m$)** | $[0, 50]\%$ | `light`: core $\le 2$, $\sigma=5$ | `medium`: $\mu=15, \sigma=5$ | `heavy`: core $\ge 30$, $\sigma=7$ |
| **Turbulence ($W$)** | $[0, 1]$ | `calm`: core $\le 0.05$, $\sigma=0.11$ | `moderate`: $\mu=0.40, \sigma=0.12$ | `strong`: core $\ge 0.75$, $\sigma=0.14$ |
| **Battery ($B$)** | $[0, 1]$ | `low`: core $\le 0.20$, $\sigma=0.11$ | `medium`: $\mu=0.50, \sigma=0.12$ | `high`: core $\ge 0.90$, $\sigma=0.10$ |
| **Error Dynamics ($E$)** | $[0, 1]$ | `small`: core $\le 0.05$, $\sigma=0.07$ | `medium`: $\mu=0.30, \sigma=0.10$ | `large`: core $\ge 0.65$, $\sigma=0.14$ |

### Live Error Dynamics Signal $E(t)$
Inside closed-loop simulation (`FuzzyAdaptiveScaler.make_gain_modifier()`), $E(t)$ is computed in real time from instantaneous multi-axis tracking error $\mathbf{e}(t)$ and error rate $\dot{\mathbf{e}}(t)$:

$$E(t) = \operatorname{clip}\!\left(0.7\,\|\tilde{\mathbf{e}}(t)\|_{\text{rms}} + 0.3\,\|\dot{\tilde{\mathbf{e}}}(t)\|_{\text{rms}},\; 0,\; 1\right).$$

### Triangular Output MFs on $[0.5, 2.0]$
Shared by $\alpha_p$, $\alpha_i$, and $\alpha_d$:
- `low`: $(0.50,\; 0.70,\; 0.90)$
- `medium`: $(0.80,\; 1.00,\; 1.20)$ — symmetric around **exact identity $1.000$**
- `high`: $(1.15,\; 1.45,\; 1.75)$
- `very_high`: $(1.55,\; 1.85,\; 2.00)$

---

## 3. Complete 81-Rule Mamdani Table & Nominal Dead-Zone

Every one of the $3^4 = 81$ combinations $(p, t, b, e)$ is assigned a physically monotonic consequent using disturbance severity scores $s_p, s_t, s_b, s_e \in \{0, 1, 2\}$ (with $s_b = 0$ for `high` battery and $s_b = 2$ for `low` battery):

1. **Nominal Identity Rule** ($s_p = s_t = s_b = s_e = 0$):
   - Maps to `("medium", "medium", "medium")` $\implies (\alpha_p, \alpha_i, \alpha_d) \approx (1.0, 1.0, 1.0)$.
   - Combined with the nominal disturbance-free dead-zone ($\Delta m < 2\%, W < 0.05, B > 0.95$), undisturbed nominal flight achieves **0.0% degradation** relative to static scaling.
2. **Disturbed Rules** (all remaining 80 combinations):
   - **Proportional ($\alpha_p$):** $\text{score}_p = s_p + s_b + s_t + \mathbb{I}(s_e \ge 1)$ — increases stiffness against mass, voltage sag, gusts, and transient error.
   - **Integral ($\alpha_i$):** $\text{score}_i = 2 s_p + 2 s_b + \mathbb{I}(s_t = 2)$ — strongly boosts integral rejection for steady-state gravity/thrust droop (payload, battery sag, strong downdrafts) while avoiding unnecessary phase lag under moderate zero-mean wind gusts.
   - **Derivative ($\alpha_d$):** $\text{score}_d = 2 s_t + \mathbb{I}(s_p \ge 1) + \mathbb{I}(s_b = 2) + \mathbb{I}(s_e \ge 1)$ — maximizes active velocity damping under turbulence and heavy-inertia transients.
   - Scores map monotonically: $0 \to \text{medium}$, $1\text{--}2 \to \text{high}$, $\ge 3 \to \text{very\_high}$.

---

## 4. Inference, Defuzzification, and Integral-Time Scheduling

1. **Antecedent Conjunction (T-Norm):** $\mu_r = \min(\mu_p, \mu_t, \mu_b, \mu_e)$.
2. **Strict Mamdani Implication (Min-Clipping):** Each output term's triangular MF is clipped at its maximum rule firing strength: $\mu_{\text{agg}}(x) = \max_j \min(w_j, \mu_j(x))$.
3. **Centroid Defuzzification:** Computed over a precomputed 151-point grid on $[0.5, 2.0]$ via `np.trapezoid(x * mu, x) / np.trapezoid(mu, x)`.
4. **Scale-Invariant Adaptive Gain Law:**

$$\begin{aligned}
K_p^{\text{adapt}}(t) &= \alpha_p(t)\, K_{p0}, \\
K_i^{\text{adapt}}(t) &= \alpha_i(t)\, K_{i0} + \max\!\big(0,\; \alpha_i(t) - 1\big)\,\gamma_i\, K_{p0}, \\
K_d^{\text{adapt}}(t) &= \alpha_d(t)\, K_{d0},
\end{aligned}$$

with $\gamma_i = 0.45\text{ s}^{-1}$. The second term in $K_i^{\text{adapt}}$ implements **adaptive inverse integral-time scheduling** ($1/T_i = \gamma_i(\alpha_i - 1)$):
- Under nominal flight ($\alpha_i = 1.0$), it vanishes identically ($K_i^{\text{adapt}} = K_{i0}$).
- Under payload or battery droop ($\alpha_i > 1.0$), it activates rapid integral rejection even when the nominal PSO baseline tuned $K_{i0}$ small.
- Because $K_{p0}$ already scales by platform dynamics ($\lambda^{1}, \lambda^{4/3}, \lambda^{5/3}$), the term is **strictly scale-invariant** across all quadrotor sizes.
