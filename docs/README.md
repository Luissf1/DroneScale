# DroneScale Project Documentation

Welcome to the **DroneScale** documentation suite. These guides are written to be both **mathematically rigorous** (for LNCS peer review) and **clear and easy to explain** (for presentations, thesis defense, and onboarding new researchers).

---

## Documentation Map

| Guide | What It Covers | Best Used For |
| :--- | :--- | :--- |
| **[Architecture & Pipeline](ARCHITECTURE.md)** | Full codebase layout, Mermaid data-flow diagram, module responsibilities, JSON schemas, and figure workflow. | Understanding how all Python files connect end-to-end. |
| **[Mathematical Formulation](MATHEMATICAL_FORMULATION.md)** | 6-DOF Newton-Euler equations, geometric similarity, exact axis-specific scaling law derivations (Dynamic vs. Froude), 16-state augmented ODE, and multi-axis fitness function. | Explaining equations in the paper and answering control-theory reviewer questions. |
| **[Fuzzy Adaptive System](FUZZY_SYSTEM.md)** | Shoulder + Gaussian input MFs, triangular output MFs, complete 81-rule Mamdani logic, strict min-clipping defuzzification, integral-time scheduling, and physical wind/battery models. | Explaining how the real-time Type-1 Mamdani FIS prevents nominal degradation and rejects disturbances. |
| **[Experimental Results & Reproducibility](EXPERIMENTAL_RESULTS.md)** | Exact verified results from the full 30-run PSO scaling analysis, real-time Mamdani disturbance suite (`D0`–`D7`), 4-way $5.0\times$ comparison (`E1`–`E5`), and LNCS figure captions/table mapping. | Preparing manuscript tables, captions, and reproducible runs. |

---

## Explaining DroneScale in 60 Seconds

1. **The Problem:** Tuning 12 PID gains for every new quadrotor size via metaheuristics (like PSO) is computationally expensive, and fixed gains degrade when payload, wind, or battery voltage change mid-flight.
2. **Stage 1 — Physics-Based Static Scaling:** Tune PID gains **once** on a $1.0\times$ nominal baseline ($m_0 = 1\text{ kg}$), then transfer them analytically to any geometrically similar quadrotor ($0.5\times$ to $5.0\times$) using exact axis-specific plant ratios:
   - Altitude ($z$): $\propto m^1$
   - Roll & Pitch ($\phi, \theta$): $\propto I/l \propto m^{4/3}$
   - Yaw ($\psi$): $\propto I_{zz} \propto m^{5/3}$
   This eliminates **75%** of offline PSO tuning effort while preserving near-optimal nominal flight.
3. **Stage 2 — Real-Time Mamdani Fuzzy Adaptation:** During flight, an 81-rule Type-1 Mamdani fuzzy supervisor monitors payload variation, wind turbulence, battery state of charge, and live tracking error dynamics to dynamically scale $(K_p, K_i, K_d)$ in real time—maintaining **0.0% degradation** in nominal hover while dramatically improving robustness under payload, wind gusts, and LiPo voltage sag.
