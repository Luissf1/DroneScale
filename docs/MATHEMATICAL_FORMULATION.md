# Mathematical Formulation & Scaling Law Derivation

This guide walks step-by-step through the physics, ODE integration, multi-axis objective function, and dimensional scaling laws implemented in **DroneScale**.

---

## 1. 6-DOF Quadrotor Rigid-Body Dynamics

Implemented in `src/dynamics/quadrotor_model.py`, the quadrotor state vector is:

$$\mathbf{x} = [x,\; y,\; z,\; \phi,\; \theta,\; \psi,\; v_x,\; v_y,\; v_z,\; p,\; q,\; r]^T \in \mathbb{R}^{12}$$

where $(x, y, z)$ is inertial position (m), $(\phi, \theta, \psi)$ are ZYX Euler angles (roll, pitch, yaw in rad), $(v_x, v_y, v_z)$ are inertial linear velocities (m/s), and $(p, q, r)$ are body angular rates (rad/s).

### Control Inputs & Propulsion Efficiency
The four virtual control channels are:
- $U_1 \in [0,\; 2 m_{\text{nom}} g]$: collective thrust force (N)
- $U_2 \in [-0.3 m_{\text{nom}} g,\; +0.3 m_{\text{nom}} g]$: roll differential thrust force (N), producing roll torque $\tau_\phi = l\,U_2$
- $U_3 \in [-0.3 m_{\text{nom}} g,\; +0.3 m_{\text{nom}} g]$: pitch differential thrust force (N), producing pitch torque $\tau_\theta = l\,U_3$
- $U_4 \in [-0.4 l m_{\text{nom}} g,\; +0.4 l m_{\text{nom}} g]$: yaw reaction torque (N$\cdot$m)

> **Why `nominal_mass` is separated from `mass`:** When extra payload $\Delta m$ is strapped onto a quadrotor, flight mass increases to $m = m_{\text{nom}}(1 + \Delta m / 100)$, **but the motors do not become more powerful**. Anchoring actuator ceilings and hover feedforward $U_{1,\text{ff}} = m_{\text{nom}} g$ to $m_{\text{nom}}$ guarantees realistic thrust margins and genuine steady-state gravity droop under payload.

Under LiPo battery depletion $B \in [0, 1]$, cell voltage drops from $4.20\text{ V}$ to $3.47\text{ V}$. Since rotor thrust scales with $\omega^2 \propto V^2$, delivered control inputs scale by:

$$\eta(B) = \big(0.826 + 0.174\,B\big)^2 \in [0.683,\; 1.000], \qquad U_k^{\text{eff}} = \eta(B)\,U_k.$$

### Newton-Euler Equations of Motion
With external 3-D wind forces $\mathbf{F}_w = [F_{wx}, F_{wy}, F_{wz}]^T$, external gust torques $\boldsymbol{\tau}_w = [\tau_{w\phi}, \tau_{w\theta}, \tau_{w\psi}]^T$, and specific linear aerodynamic damping rate $K_f = 0.1\text{ s}^{-1}$:

$$\begin{aligned}
\dot{v}_x &= \frac{(\sin\psi\sin\phi + \cos\psi\sin\theta\cos\phi)\,U_1^{\text{eff}} + F_{wx}}{m} - K_f v_x \\
\dot{v}_y &= \frac{(-\cos\psi\sin\phi + \sin\psi\sin\theta\cos\phi)\,U_1^{\text{eff}} + F_{wy}}{m} - K_f v_y \\
\dot{v}_z &= \frac{(\cos\theta\cos\phi)\,U_1^{\text{eff}} + F_{wz}}{m} - g - K_f v_z
\end{aligned}$$

$$\begin{aligned}
\dot{p} &= \frac{l\,U_2^{\text{eff}} + \tau_{w\phi} + q r (I_{yy} - I_{zz})}{I_{xx}} \\
\dot{q} &= \frac{l\,U_3^{\text{eff}} + \tau_{w\theta} + p r (I_{zz} - I_{xx})}{I_{yy}} \\
\dot{r} &= \frac{U_4^{\text{eff}} + \tau_{w\psi} + p q (I_{xx} - I_{yy})}{I_{zz}}
\end{aligned}$$

---

## 2. Pure 16-State Augmented ODE & Anti-Windup

Implemented in `src/simulation/simulator.py`, the closed-loop PID controller regulates $\mathbf{e} = [z_{\text{des}}-z,\; \phi_{\text{des}}-\phi,\; \theta_{\text{des}}-\theta,\; \psi_{\text{des}}-\psi]^T$ with $\dot{\mathbf{e}} = [-v_z, -p, -q, -r]^T$:

$$\mathbf{U}_{\text{raw}} = \mathbf{K}_p \odot \mathbf{e} + \mathbf{K}_i \odot \mathbf{I}_e + \mathbf{K}_d \odot \dot{\mathbf{e}} + \begin{bmatrix} m_{\text{nom}} g \\ 0 \\ 0 \\ 0 \end{bmatrix}, \qquad \mathbf{U} = \operatorname{clip}(\mathbf{U}_{\text{raw}}, \mathbf{U}_{\min}, \mathbf{U}_{\max}).$$

Rather than mutating an external integral variable inside an adaptive Runge-Kutta callback (which corrupts integral gain with step-count noise), the four integral error states $\mathbf{I}_e \in \mathbb{R}^4$ are augmented directly into a **pure 16-state ODE** $\mathbf{y} = [\mathbf{x};\; \mathbf{I}_e]$ with continuous clamping anti-windup:

$$\dot{I}_{e,k} = \begin{cases} 0 & \text{if } (U_{\text{raw},k} \ge U_{\max,k} \text{ and } e_k > 0) \text{ or } (U_{\text{raw},k} \le U_{\min,k} \text{ and } e_k < 0), \\ e_k & \text{otherwise.} \end{cases}$$

---

## 3. Geometric Similarity & Exact Axis-Specific Scaling Laws

Given mass scale factor $\lambda = m / m_0$ and constant structural density:

$$m = \lambda m_0, \qquad l = \lambda^{1/3} l_0, \qquad I_{ii} = \lambda^{5/3} I_{ii,0}.$$

Linearizing each axis around hover yields three distinct plant inertia-to-input ratios:
1. **Altitude:** $m \ddot{z} = \Delta U_1 \implies$ plant scale $\propto m \propto \lambda^{1}$
2. **Roll / Pitch:** $I_{xx}\ddot{\phi} = l\,U_2 \implies$ plant scale $\propto \frac{I_{xx}}{l} \propto m l \propto \lambda^{4/3}$
3. **Yaw:** $I_{zz}\ddot{\psi} = U_4 \implies$ plant scale $\propto I_{zz} \propto m l^2 \propto \lambda^{5/3}$

### Regime A — Exact Dynamic Similarity (Fixed Wall-Clock Bandwidth, `mode="dynamic"`)
When the control objective evaluates tracking performance on a fixed wall-clock horizon ($t \in [0, 10]\text{ s}$), preserving identical closed-loop poles $s^3 + \frac{K_d}{P}s^2 + \frac{K_p}{P}s + \frac{K_i}{P} = 0$ requires scaling all three gains on each axis by that axis's plant ratio $P / P_0$:

| Axis | Plant Ratio $P / P_0$ | Theoretical Mass Exponents $(K_p, K_i, K_d)$ |
| :--- | :---: | :---: |
| **Altitude ($z$)** | $m / m_0$ | $(1.000,\; 1.000,\; 1.000)$ |
| **Roll & Pitch ($\phi, \theta$)** | $(I/l) / (I_0/l_0)$ | $(4/3,\; 4/3,\; 4/3) \approx (1.333,\; 1.333,\; 1.333)$ |
| **Yaw ($\psi$)** | $I_{zz} / I_{zz,0}$ | $(5/3,\; 5/3,\; 5/3) \approx (1.667,\; 1.667,\; 1.667)$ |

Notice also that the Euler gyroscopic ratios $(I_{yy}-I_{zz})/I_{xx}$, $(I_{zz}-I_{xx})/I_{yy}$, and $(I_{xx}-I_{yy})/I_{zz}$ are **strictly invariant** under geometric similarity.

### Regime B — Gravitational Froude Similarity (`mode="froude"`)
If time itself is rescaled by the gravitational Froude timescale $\tau = \sqrt{l / g} \propto \lambda^{1/6}$, then $(K_p, K_i, K_d)$ acquire additional time-scaling factors $(\tau^{-2}, \tau^{-3}, \tau^{-1}) = (l^{-1}, l^{-3/2}, l^{-1/2})$:

| Axis | $K_p$ Exponent | $K_i$ Exponent | $K_d$ Exponent |
| :--- | :---: | :---: | :---: |
| **Altitude ($z$)** | $2/3 \approx 0.667$ | $1/2 = 0.500$ | $5/6 \approx 0.833$ |
| **Roll & Pitch ($\phi, \theta$)** | $1.000$ | $5/6 \approx 0.833$ | $7/6 \approx 1.167$ |
| **Yaw ($\psi$)** | $4/3 \approx 1.333$ | $7/6 \approx 1.167$ | $3/2 = 1.500$ |

Both regimes—plus the legacy `uniform_froude` ablation—are implemented in `src/scaling/scaling_laws.py` and compared quantitatively in `experiments/run_scaling_analysis.py`.

---

## 4. Multi-Axis Objective Function & Joint PSO

For each trajectory over $t \in [0, 10]\text{ s}$, every active controlled axis $k \in \{z, \phi, \theta, \psi\}$ has normalized tracking error $\tilde{e}_k(t) = e_k(t) / \max(|r_k|, s_k)$ with characteristic scales $s = [1.0\text{ m}, 0.1\text{ rad}, 0.1\text{ rad}, 0.5\text{ rad}]$. Averaging `t_settling`, `overshoot`, `ITSE`, and `IAE` across all active axes and adding a dimensionless LQR control-effort energy term $E_u = \int_0^T \sum_{k=1}^4 (\Delta U_{\text{raw},k} / U_{k,\text{scale}})^2\,dt$ yields:

$$J = 0.30\min\!\left(\frac{t_s}{10}, 1\right) + 0.30\min\!\left(\frac{M_p}{100}, 1\right) + 0.20\min\!\left(\frac{\text{ITSE}}{50}, 1\right) + 0.20\min\!\left(\frac{\text{IAE}}{20}, 1\right) + 0.15\min\!\left(\frac{E_u}{4}, 1\right).$$

**Why the LQR control-effort term matters:** Without $E_u$, step-response tracking error decreases monotonically as gains go to $+\infty$, pinning PSO solutions against upper box walls. Including scale-invariant $E_u$ guarantees a **strictly convex interior optimum** on all four axes, ensuring that empirical power-law exponents reflect true vehicle physics rather than search-box boundaries.

Finally, each platform variant optimizes the **joint 5-scenario mean** $\bar{J}(\mathbf{K}) = \frac{1}{5}\sum_{j=1}^5 J_{E_j}(\mathbf{K})$ directly using size-scaled search bounds (`PSOBounds.scaled_for()`).
