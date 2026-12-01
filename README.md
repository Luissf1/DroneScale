# DroneScale: Fuzzy Adaptive Scaling of PSO-Optimized PID Controllers for Quadrotor UAVs

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

**DroneScale** is the companion scientific Python codebase for the Springer LNCS manuscript *"Fuzzy Adaptive Scaling of PSO-Optimized PID Controllers for Quadrotor UAVs"*. It implements a two-stage hybrid quadrotor control methodology:

1. **Stage 1 — Physics-Based Axis-Specific Gain Scaling:** Optimize a 12-parameter PID controller **once** on a $1.0\times$ nominal baseline ($m_0 = 1.0\text{ kg}, l_0 = 0.25\text{ m}$) using multi-run joint Particle Swarm Optimization (PSO), then transfer gains analytically across geometrically similar quadrotors ($0.5\times$ Micro, $2.0\times$ Medium, $5.0\times$ Large) with **75% less offline optimization effort** and **$< 1.4\%$ degradation** relative to full target re-optimization.
2. **Stage 2 — Real-Time Type-1 Mamdani Fuzzy Adaptation:** Supervise the scaled PID gains online using a complete, physically monotonic 81-rule Type-1 Mamdani fuzzy inference system (shoulder + Gaussian input MFs, strict min-clipping centroid defuzzification, nominal identity dead-zone, and scale-invariant altitude integral-time scheduling) to reject unmodeled payload, 3-D wind gusts, and LiPo battery voltage sag with **0.0% nominal degradation** and **+16.74% average robustness improvement** across 24 platform–disturbance tests.

---

## Key Verified Results (v2.0)

- **Empirical Power-Law Validation (All 4 Platforms, Zero Outliers Excluded, 30-Run Joint PSO):**
  - Altitude: $K_{p,z} \propto m^{1.008}$ ($R^2 = 0.9999$, theory $m^{1.000}$), $K_{d,z} \propto m^{1.005}$ ($R^2 = 0.9999$)
  - Roll / Pitch: $K_{p,\phi/\theta} \propto m^{1.349}$ ($R^2 = 0.9987$, theory $I/l \propto m^{1.333}$)
  - Yaw: $K_{p,\psi} \propto m^{1.530}$ ($R^2 = 0.9991$, theory $I_{zz} \propto m^{1.667}$ under $lmg$ torque saturation)
- **Zero-Reoptimization Transfer (`E1`–`E5` Mean Fitness):**
  - **+45.5%** ($0.5\times$), **+63.9%** ($2.0\times$), and **+85.0%** ($5.0\times$) improvement over unscaled transfer
  - Only **+0.33%** ($0.5\times$), **+0.39%** ($2.0\times$), and **+1.36%** ($5.0\times$) degradation vs. 30-run target-native PSO re-optimization (**+0.69% mean**)
- **Real-Time Mamdani Fuzzy Adaptation (`D0`–`D7` across $0.5\times, 2.0\times, 5.0\times$):**
  - **+16.74% overall mean improvement** across all 24 platform–scenario pairs (**0 degradations**: min `+0.00%`, max `+47.86%`)
  - **+0.0%** Nominal degradation, **+47.9%** Payload $+15\%$, **+26.6%** Payload $+30\%$, **+18.7%** Battery $20\%$, **+17.4%** Combined (peak $+26.6\%$ Micro), **+10.0%** Strong Wind (peak $+22.3\%$ Micro)

---

## Documentation (`docs/`)

Full, easy-to-explain project documentation is organized in [`docs/`](docs/README.md):

- [`docs/README.md`](docs/README.md) — Documentation index & 60-second project overview
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — End-to-end Mermaid pipeline, module inventory, and JSON schemas
- [`docs/MATHEMATICAL_FORMULATION.md`](docs/MATHEMATICAL_FORMULATION.md) — 6-DOF Newton-Euler ODEs, 16-state augmented integration, exact Dynamic vs. Froude scaling derivations, and LQR-regularized multi-axis fitness
- [`docs/FUZZY_SYSTEM.md`](docs/FUZZY_SYSTEM.md) — Shoulder/Gaussian MFs, complete 81-rule Mamdani logic, strict min-clipping defuzzification, and scale-invariant integral-time scheduling
- [`docs/EXPERIMENTAL_RESULTS.md`](docs/EXPERIMENTAL_RESULTS.md) — Full publication tables (Tables 3–6) and Springer LNCS figure captions

---

## Repository Structure

```text
DroneScale/
├── config/
│   └── default_config.yaml          # Unified YAML configuration for physics, PSO, sim & fuzzy FIS
├── docs/                            # Complete mathematical, architectural & experimental docs
│   ├── README.md
│   ├── ARCHITECTURE.md
│   ├── MATHEMATICAL_FORMULATION.md
│   ├── FUZZY_SYSTEM.md
│   └── EXPERIMENTAL_RESULTS.md
├── experiments/
│   ├── run_scaling_analysis.py      # Parallelized 30-run joint E1–E5 PSO + transfer & ablations
│   ├── run_fuzzy_adaptive.py        # Real-time closed-loop Mamdani FIS across D0–D7
│   └── run_comparison.py            # 4-way E1–E5 operational benchmark on 5.0x platform
├── figures/                         # Springer LNCS-compliant Figures 1–4 (300 DPI PNG + vector PDF)
│   ├── fig1_kp_scaling.{png,pdf}
│   ├── fig2_performance.{png,pdf}
│   ├── fig3_scenarios.{png,pdf}
│   └── fig4_fuzzy_improvements.{png,pdf}
├── notebooks/
│   └── analysis_demo.ipynb          # Auto-discovering interactive Figure 1 notebook
├── results/                         # Verified v2.0 JSON experiment artifacts
│   ├── scaling_20261130_221013/
│   ├── fuzzy_20261201_060026/
│   └── comparison_20261201_060038/
├── src/
│   ├── analysis/                    # Transfer metrics, power-law fits & LNCS visualization
│   ├── control/                     # Type-1 Mamdani FuzzyAdaptiveScaler & standalone PID
│   ├── dynamics/                    # 6-DOF QuadrotorDynamics (wind, LiPo sag, scaled ceilings)
│   ├── optimization/                # Vectorized PSOOptimizer & size-scaled PSOBounds
│   ├── scaling/                     # Axis-specific ScalingLaw (dynamic / froude / uniform_froude)
│   ├── simulation/                  # Pure 16-state RK4/RK45 Simulator & disturbance scenarios
│   └── utils/                       # YAML config loader
├── tests/                           # 24 unit tests covering dynamics, ODE, scaling, PSO & FIS
├── figure.py                        # Regenerates all 4 LNCS figures from latest JSON artifacts
├── requirements.txt
├── setup.py
└── LICENSE
```

---

## Installation

Requires **Python 3.9+** and **NumPy $\ge 2.0$** (`np.trapezoid`).

```bash
git clone https://github.com/Luissf1/DroneScale.git
cd DroneScale
python -m venv venv

# Linux / macOS
source venv/bin/activate
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## Reproduction Commands

Run all commands from the repository root:

```bash
# 1. Run full 24-test verification suite (~5 s)
python -m pytest tests/ -v

# 2. Scaling analysis & transfer validation
python experiments/run_scaling_analysis.py --rapido          # Fast smoke test (~1 min)
python experiments/run_scaling_analysis.py --workers 4       # Full 30-run paper budget (~27 min on 4 CPUs)

# 3. Real-time closed-loop Mamdani fuzzy disturbance experiment (~5 s)
python experiments/run_fuzzy_adaptive.py

# 4. Four-way 5.0x operational scenario comparison (~2 min)
python experiments/run_comparison.py

# 5. Regenerate all 4 Springer LNCS figures (PNG + PDF) into figures/
python figure.py
```

---

## Citation & License

```bibtex
@inproceedings{silvareyes2026dronescale,
  author    = {Silva Reyes, Luis Adri{\'a}n},
  title     = {Fuzzy Adaptive Scaling of PSO-Optimized PID Controllers for Quadrotor UAVs},
  booktitle = {Lecture Notes in Computer Science (LNCS)},
  year      = {2026}
}
```

Licensed under the **MIT License** — see [`LICENSE`](LICENSE).
