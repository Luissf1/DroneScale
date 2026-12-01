# DroneScale Software Architecture & Pipeline Specification

This document describes the complete software architecture, module contracts, execution flow, and output data schemas of **DroneScale v2.0** (post-scientific overhaul).

---

## 1. End-to-End Pipeline Diagram

```mermaid
flowchart TD
    CFG["config/default_config.yaml<br/>(load_config)"] --> EXP1["experiments/run_scaling_analysis.py"]
    CFG --> EXP2["experiments/run_fuzzy_adaptive.py"]
    CFG --> EXP3["experiments/run_comparison.py"]

    A["QuadrotorParameters & generate_variants()<br/>(0.5x, 1.0x, 2.0x, 5.0x)"] --> B["QuadrotorDynamics<br/>(6-DOF Newton-Euler + Wind + LiPo Sag)"]
    S1["Canonical Scenarios E1-E5<br/>(scenarios.py)"] --> C["Simulator<br/>(Pure 16-State RK4/RK45 + Multi-Axis LQR Cost)"]
    B --> C
    C --> D["PSOOptimizer (Joint E1-E5, 30 runs)<br/>(PSOBounds.scaled_for, ProcessPoolExecutor)"]
    D --> EXP1
    EXP1 --> E["results/scaling_*/scaling_results.json<br/>(12 Gains, Exponents, Transfers, Ablations)"]

    E --> F["ScalingLaw.scale_gains()<br/>(dynamic / froude / uniform_froude)"]
    F --> G["FuzzyAdaptiveScaler<br/>(81-Rule Strict Mamdani + ShoulderMF + Integral-Time)"]
    S2["Disturbance Scenarios D0-D7<br/>(Payload + 3-D Wind + LiPo Voltage Sag)"] --> EXP2
    G --> EXP2
    EXP2 --> I["results/fuzzy_*/fuzzy_results.json"]

    F --> EXP3
    G --> EXP3
    EXP3 --> K["results/comparison_*/comparison_results.json"]

    E --> FIG["figure.py & visualization.py<br/>(LNCS-Clean PNG + Vector PDF)"]
    I --> FIG
    K --> FIG
    FIG --> OUT["figures/fig1..fig4.{png,pdf}"]
```

---

## 2. Module Inventory & Responsibilities

| Module | Primary Symbols | Responsibility |
| :--- | :--- | :--- |
| `config/default_config.yaml` | YAML config | Single source of truth for baseline airframe physics, scaling modes, PSO hyperparameters, cost weights, RK4 settings, and fuzzy implication mode. |
| `src/utils/config_loader.py` | `load_config`, `ensure_dir` | Loads YAML configuration into all three experiment scripts. |
| `src/dynamics/quadrotor_model.py` | `QuadrotorParameters`, `QuadrotorDynamics` | 6-DOF Newton-Euler rigid-body model with nominal gravity feedforward (`m_nom * g`), physically scaled actuator ceilings, LiPo voltage sag (`thrust_efficiency`), 3-D external wind forces/torques, and `make_scaled_copy()` / `make_disturbed_copy()`. |
| `src/simulation/scenarios.py` | `Scenario`, `get_default_scenarios`, `get_disturbance_scenarios`, `battery_to_thrust_efficiency`, `make_wind_disturbance` | Defines `E1`–`E5` and `D0`–`D7`, LiPo $V^2$ propulsion efficiency curve, and deterministic multi-frequency 3-D wind gust generator. |
| `src/simulation/simulator.py` | `SimulationResult`, `Simulator` | Pure 16-state augmented ODE integrator (`[x(12), integral_errors(4)]`) with clamping anti-windup, supporting deterministic `RK4` and adaptive `RK45`, multi-axis normalized tracking metrics + LQR control-effort energy, real-time `gain_modifier` callbacks, and vectorized `simulate_batch_multi()`. |
| `src/scaling/scaling_laws.py` | `ScalingLaw`, `GAIN_NAMES`, `generate_variants` | Implements `dynamic` (fixed-bandwidth), `froude` (gravitational timescale), and `uniform_froude` (legacy ablation) gain transfer laws, analytical `theoretical_exponents()`, and univariate log-log `compute_exponents()`. |
| `src/optimization/pso_optimizer.py` | `PSOConfig`, `PSOBounds`, `PSOOptimizer` | Vectorized inertia-weighted PSO with isolated `np.random.default_rng`, per-dimension cognitive/social updates, size-scaled bounds (`PSOBounds.scaled_for`), and `batch_fitness_func` interface. |
| `src/control/fuzzy_adaptive.py` | `GaussianMF`, `ShoulderMF`, `TriangularMF`, `FuzzyAdaptiveScaler` | 4-input, 3-output, 81-rule Type-1 Mamdani FIS with boundary shoulders, nominal identity dead-zone, strict min-clipping centroid defuzzification, integral-time scheduling, and closed-loop `make_gain_modifier()`. |
| `src/control/pid_controller.py` | `PIDGains`, `PIDController` | Standalone single-axis discrete PID controller with conditional-integration anti-windup (utility class for single-axis prototyping). |
| `src/analysis/metrics.py` | `compute_transfer_metrics`, `summarize_improvements`, `fit_power_law` | Computes transfer degradation/improvement percentages, summary statistics, and log-log power-law regressions. |
| `src/analysis/visualization.py` | `plot_kp_scaling`, `plot_performance_comparison`, `plot_scenario_breakdown`, `plot_fuzzy_improvements` | Exports Springer LNCS-compliant Figures 1–4 at 300 DPI PNG + optional vector PDF, with no embedded `"Figure X:"` headers. |
| `experiments/run_scaling_analysis.py` | `optimize_variant_joint`, `main` | Parallel multi-run joint `E1`–`E5` PSO across `0.5x–5.0x`, exponent fitting, transfer + ablation validation, JSON + Figs. 1–2. |
| `experiments/run_fuzzy_adaptive.py` | `load_baseline_gains`, `evaluate_disturbance_pair`, `main` | Evaluates static scaled vs. real-time closed-loop Mamdani fuzzy adaptation over `D0`–`D7` across `0.5x, 2.0x, 5.0x`, JSON + Fig. 4. |
| `experiments/run_comparison.py` | `main` | Four-way benchmark (Unscaled, Static Scaled, Fuzzy Adaptive, Target Re-Optimized PSO) on `5.0x` across `E1`–`E5` under operational disturbances, JSON + Fig. 3. |
| `figure.py` | `find_latest_json`, `main` | Regenerates all 4 LNCS-clean figures (`figures/fig1..fig4.{png,pdf}`) from the newest JSON artifacts. |

---

## 3. Output JSON Schemas

### `scaling_results.json`
```json
{
  "scaling_mode": "dynamic",
  "optimal_gains": { "0.5": [...], "1.0": [...], "2.0": [...], "5.0": [...] },
  "gain_names": ["Kp_z", "Ki_z", "Kd_z", "...", "Kd_psi"],
  "run_stats": {
    "1.0": { "best_fitness": 0.056, "mean_fitness": 0.058, "std_fitness": 0.002, "num_runs": 30, "elapsed_sec": 300.0 }
  },
  "exponents": {
    "Kp_z": { "constant": 9.1, "mass_exponent": 1.00, "r_squared": 0.999, "theoretical_dynamic": 1.0, "theoretical_froude": 0.667 }
  },
  "transfer": [
    {
      "target_factor": 5.0,
      "scaling_mode": "dynamic",
      "fit_optimal": 0.056,
      "fit_scaled": 0.057,
      "fit_unscaled": 0.330,
      "e1_fit_optimal": 0.048,
      "e1_fit_scaled": 0.048,
      "e1_fit_unscaled": 0.290,
      "improvement": 82.7,
      "degradation_scaled": 1.8
    }
  ],
  "ablations": { "froude": [...], "uniform_froude": [...] },
  "budget": "full",
  "timestamp": "ISO-8601"
}
```

### `fuzzy_results.json`
```json
{
  "baseline_source": "results/scaling_.../scaling_results.json",
  "scaling_mode": "dynamic",
  "implication": "mamdani",
  "integral_time_gain": 0.45,
  "evaluation_reference": "E1 ([1.0, 0.0, 0.0, 0.0])",
  "results": [
    {
      "target_factor": 0.5,
      "scenario_code": "D1",
      "scenario": "Payload +15%",
      "static_fitness": 0.332,
      "fuzzy_fitness": 0.140,
      "improvement": 57.9,
      "static_t_settling": 10.0,
      "fuzzy_t_settling": 3.2,
      "mean_alpha_p": 1.45,
      "mean_alpha_i": 1.50,
      "mean_alpha_d": 1.38
    }
  ],
  "per_scenario_mean_improvement": { "Nominal": 0.0, "Payload +15%": 57.9 },
  "summary": { "mean": 17.5, "std": 16.0, "min": 0.0, "max": 57.9 },
  "timestamp": "ISO-8601"
}
```

### `comparison_results.json`
```json
{
  "target_factor": 5.0,
  "disturbance_profile": { "payload_pct": 15.0, "turbulence": 0.4, "battery": 0.85 },
  "scenarios": ["E1", "E2", "E3", "E4", "E5"],
  "fit_unscaled": [...],
  "fit_static": [...],
  "fit_fuzzy": [...],
  "fit_optimal": [...],
  "timestamp": "ISO-8601"
}
```
