"""
Fuzzy Adaptive Scaling Experiment
==================================

Compares static axis-specific scaled PID gains against real-time closed-loop
Type-1 Mamdani fuzzy-adaptive PID control across eight physical disturbance
scenarios (D0–D7) and three target quadrotor sizes (0.5x, 2.0x, 5.0x).

Key scientific properties:
    1. Loads configuration from ``config/default_config.yaml`` and baseline
       1.0x PSO gains from the newest full-budget ``scaling_results.json``.
    2. Applies physically faithful disturbances:
       - Extra payload increases flight mass and moments of inertia while
         keeping motor thrust limits anchored to ``nominal_mass``.
       - Battery depletion reduces propulsion efficiency via LiPo voltage
         sag ``eta(B) ~ (V / V_full)^2``.
       - Wind turbulence injects time-varying multi-frequency 3-D forces
         and rotational gust torques directly into the Newton-Euler ODE.
    3. Executes TRUE real-time closed-loop fuzzy adaptation at every RK4 step
       via ``FuzzyAdaptiveScaler.make_gain_modifier()`` driven by live
       tracking errors and rates.
    4. Logs both E1-only disturbance results (Table 5) and E1–E5 nominal
       baseline values (Table 4 / Table 6 consistency) alongside mean/peak
       adaptive gain factors (alpha_p, alpha_i, alpha_d).

Usage:
    python experiments/run_fuzzy_adaptive.py
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np

# Allow running from the repository root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.analysis.metrics import summarize_improvements
from src.analysis.visualization import plot_fuzzy_improvements
from src.control.fuzzy_adaptive import FuzzyAdaptiveScaler
from src.dynamics.quadrotor_model import QuadrotorDynamics, QuadrotorParameters
from src.scaling.scaling_laws import ScalingLaw, generate_variants
from src.simulation.scenarios import (
    Scenario,
    battery_to_thrust_efficiency,
    get_disturbance_scenarios,
    make_wind_disturbance,
)
from src.simulation.simulator import Simulator
from src.utils.config_loader import load_config


# Fallback 1.0x gains if no scaling_results.json exists yet.
_DEFAULT_BASELINE_GAINS = np.array(
    [
        12.5, 0.25, 6.2,    # Altitude
        8.0, 0.15, 3.0,     # Roll
        8.0, 0.15, 3.0,     # Pitch
        4.5, 0.10, 1.8,     # Yaw
    ],
    dtype=float,
)


def load_baseline_gains(prefer_budget: str = "full") -> Tuple[np.ndarray, str, str]:
    """
    Load the 1.0x optimal PID gains from the newest scaling run.

    Prefers completed ``budget == 'full'`` runs over rapid smoke-test runs,
    sorting deterministically by the ISO timestamp inside each JSON.
    """
    candidates = glob.glob("results/scaling_*/scaling_results.json")
    if not candidates:
        print("[fuzzy] No scaling_results.json found; using default baseline gains.")
        return _DEFAULT_BASELINE_GAINS, "default", "dynamic"

    loaded = []
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        ts = data.get("timestamp", "")
        gains = data.get("optimal_gains", {}).get("1.0")
        budget = data.get("budget", "unknown")
        mode = data.get("scaling_mode", "dynamic")
        if ts and gains and len(gains) == 12:
            loaded.append((budget, ts, path, gains, mode))

    if not loaded:
        print("[fuzzy] No valid scaling results found; using default baseline gains.")
        return _DEFAULT_BASELINE_GAINS, "default", "dynamic"

    preferred = [x for x in loaded if x[0] == prefer_budget]
    pool = preferred if preferred else loaded
    pool.sort(key=lambda x: x[1], reverse=True)
    budget, ts, path, gains, mode = pool[0]

    if budget == "rapid":
        print(
            "[fuzzy] WARNING: baseline loaded from a RAPID-budget run. "
            "Run `python experiments/run_scaling_analysis.py` for full paper baselines."
        )

    print(f"[fuzzy] Loaded 1.0x baseline from {path} (budget={budget}, mode={mode}, ts={ts})")
    return np.asarray(gains, dtype=float), path, mode


def build_dynamics(variant: Dict[str, float], base_cfg: dict) -> QuadrotorDynamics:
    """Construct nominal QuadrotorDynamics for a geometrically scaled variant."""
    params = QuadrotorParameters(
        mass=variant["mass"],
        arm_length=variant["arm_length"],
        Ixx=variant["Ixx"],
        Iyy=variant["Iyy"],
        Izz=variant["Izz"],
        gravity=base_cfg["gravity"],
        friction=base_cfg["friction"],
    )
    return QuadrotorDynamics(params)


def evaluate_disturbance_pair(
    base_dynamics: QuadrotorDynamics,
    scaled_gains: np.ndarray,
    scenario: Scenario,
    fuzzy: FuzzyAdaptiveScaler,
    cost_weights: Tuple[float, float, float, float],
    effort_weight: float,
    sim_cfg: dict,
) -> Dict[str, float]:
    """
    Evaluate both Static Scaled and Real-Time Fuzzy Adaptive controllers on
    identical disturbed plant physics and identical wind gusts.
    """
    eta = battery_to_thrust_efficiency(scenario.battery)
    disturbed_dyn = base_dynamics.make_disturbed_copy(
        payload_pct=scenario.payload_pct,
        thrust_efficiency=eta,
    )
    wind_fn = make_wind_disturbance(
        turbulence=scenario.turbulence,
        nominal_mass=base_dynamics.params.nominal_mass,
        arm_length=base_dynamics.params.arm_length,
        gravity=base_dynamics.params.gravity,
        seed=1234,
    )

    sim = Simulator(
        disturbed_dyn,
        t_span=(sim_cfg["t_start"], sim_cfg["t_end"]),
        n_points=sim_cfg["n_points"],
        tol_settling=sim_cfg["tol_settling"],
        cost_weights=cost_weights,
        effort_weight=effort_weight,
        method=sim_cfg.get("method", "RK4"),
    )

    # 1. Static scaled baseline (constant gains)
    res_static = sim.simulate(
        scaled_gains,
        scenario.reference,
        disturbance_fn=wind_fn,
    )

    # 2. Real-time closed-loop fuzzy adaptive controller
    alpha_hist: List[Tuple[float, float, float, float]] = []
    gain_mod = fuzzy.make_gain_modifier(
        base_gains=scaled_gains,
        payload_variation=scenario.payload_pct,
        turbulence_level=scenario.turbulence,
        battery_state=scenario.battery,
        reference=scenario.reference,
        history=alpha_hist,
    )
    res_fuzzy = sim.simulate(
        scaled_gains,
        scenario.reference,
        gain_modifier=gain_mod,
        disturbance_fn=wind_fn,
    )

    fit_static = float(res_static.fitness)
    fit_fuzzy = float(res_fuzzy.fitness)
    improvement = (
        (fit_static - fit_fuzzy) / fit_static * 100.0 if fit_static > 0 else 0.0
    )

    if alpha_hist:
        arr = np.asarray(alpha_hist, dtype=float)
        mean_ap, mean_ai, mean_ad = float(np.mean(arr[:, 1])), float(np.mean(arr[:, 2])), float(np.mean(arr[:, 3]))
    else:
        mean_ap = mean_ai = mean_ad = 1.0

    return {
        "static_fitness": fit_static,
        "fuzzy_fitness": fit_fuzzy,
        "improvement": float(improvement),
        "static_t_settling": float(res_static.metrics["t_settling"]),
        "fuzzy_t_settling": float(res_fuzzy.metrics["t_settling"]),
        "static_IAE": float(res_static.metrics["IAE"]),
        "fuzzy_IAE": float(res_fuzzy.metrics["IAE"]),
        "mean_alpha_p": mean_ap,
        "mean_alpha_i": mean_ai,
        "mean_alpha_d": mean_ad,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Mamdani fuzzy adaptive experiment")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_cfg = cfg["baseline"]
    sim_cfg = cfg["simulation"]
    fuzzy_cfg = cfg.get("fuzzy", {})
    cost_weights = tuple(cfg["cost_weights"])
    effort_weight = float(cfg.get("effort_weight", 0.15))

    baseline_gains, baseline_source, scaling_mode = load_baseline_gains(prefer_budget="full")

    os.makedirs(args.output, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.output, f"fuzzy_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 72)
    print("REAL-TIME MAMDANI FUZZY ADAPTIVE SCALING EXPERIMENT (D0-D7)")
    print("=" * 72)

    base_inertia = (base_cfg["Ixx"], base_cfg["Iyy"], base_cfg["Izz"])
    variants = generate_variants(
        base_mass=base_cfg["mass"],
        base_arm_length=base_cfg["arm_length"],
        size_factors=list(cfg["size_factors"]),
        base_inertia=base_inertia,
    )
    scenarios = get_disturbance_scenarios()
    fuzzy = FuzzyAdaptiveScaler(
        implication=fuzzy_cfg.get("implication", "mamdani"),
        use_deadzone=True,
    )
    scaler = ScalingLaw(
        base_cfg["mass"],
        base_cfg["arm_length"],
        np.array(base_inertia),
        mode=scaling_mode,
    )

    results: List[Dict] = []

    for target_factor in [f for f in sorted(variants.keys()) if not np.isclose(f, 1.0)]:
        v = variants[target_factor]
        dyn = build_dynamics(v, base_cfg)
        I_t = np.array([v["Ixx"], v["Iyy"], v["Izz"]])
        scaled_gains = scaler.scale_gains(
            baseline_gains, v["mass"], v["arm_length"], target_inertia=I_t
        )

        print(f"\n[{target_factor}x] mass={v['mass']:.3f} kg, l={v['arm_length']:.3f} m")

        for sc in scenarios:
            row = evaluate_disturbance_pair(
                dyn, scaled_gains, sc, fuzzy, cost_weights, effort_weight, sim_cfg
            )
            entry = {
                "target_factor": float(target_factor),
                "scenario_code": sc.code,
                "scenario": sc.name,
                **row,
            }
            results.append(entry)

            print(
                f"   {sc.code} {sc.name:15s}: "
                f"static={row['static_fitness']:.4f}, "
                f"fuzzy={row['fuzzy_fitness']:.4f}, "
                f"impr={row['improvement']:+6.1f}%  "
                f"[alpha=({row['mean_alpha_p']:.2f},{row['mean_alpha_i']:.2f},{row['mean_alpha_d']:.2f})]"
            )

    improvements = [r["improvement"] for r in results]
    summary = summarize_improvements(improvements)

    # Compute per-scenario 3-platform arithmetic means (used in Figure 4)
    scenario_names = [s.name for s in scenarios]
    per_scenario_means: Dict[str, float] = {}
    mean_improvements: List[float] = []
    for name in scenario_names:
        vals = [r["improvement"] for r in results if r["scenario"] == name]
        m_val = float(np.mean(vals)) if vals else 0.0
        per_scenario_means[name] = m_val
        mean_improvements.append(m_val)

    print("\n" + "=" * 72)
    print(
        f"Overall 24-case mean improvement: {summary['mean']:+.2f}% "
        f"(std={summary['std']:.2f}%, min={summary['min']:+.2f}%, max={summary['max']:+.2f}%)"
    )
    print("=" * 72)

    json_path = os.path.join(out_dir, "fuzzy_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "baseline_source": baseline_source,
                "scaling_mode": scaling_mode,
                "implication": fuzzy.implication,
                "integral_time_gain": fuzzy.integral_time_gain,
                "evaluation_reference": "E1 ([1.0, 0.0, 0.0, 0.0])",
                "results": results,
                "per_scenario_mean_improvement": per_scenario_means,
                "summary": summary,
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )
    print(f"Saved: {json_path}")

    fig_path = plot_fuzzy_improvements(
        scenario_names,
        mean_improvements,
        output_path=os.path.join(out_dir, "fig4_fuzzy_improvements.png"),
    )
    print(f"Figure 4: {fig_path}")


if __name__ == "__main__":
    main()
