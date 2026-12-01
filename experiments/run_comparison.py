"""
Four-Way Scenario Comparison Experiment (Figure 3)
==================================================

Compares four controllers on the Large (5.0x) target platform across all five
canonical flight maneuvers (E1–E5) under realistic operational conditions
(moderate payload +15% and moderate wind gusts W = 0.4):
    1. Unscaled Transfer (1.0x baseline gains applied directly to 5.0x)
    2. Static Scaled Transfer (1.0x gains transferred via exact dynamic scaling)
    3. Real-Time Mamdani Fuzzy Adaptive (Static Scaled + closed-loop FIS)
    4. Target-Native Re-Optimized PSO (freshly tuned on 5.0x with scaled bounds)

Evaluating E1–E5 under realistic disturbances highlights why Static Scaling
recovers nominal dynamics while Fuzzy Adaptation closes the remaining gap
under payload and turbulence.

Usage:
    python experiments/run_comparison.py
    python experiments/run_comparison.py --rapido
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.run_fuzzy_adaptive import load_baseline_gains
from src.analysis.visualization import plot_scenario_breakdown
from src.control.fuzzy_adaptive import FuzzyAdaptiveScaler
from src.dynamics.quadrotor_model import QuadrotorDynamics, QuadrotorParameters
from src.optimization.pso_optimizer import PSOBounds, PSOConfig, PSOOptimizer
from src.scaling.scaling_laws import ScalingLaw, generate_variants
from src.simulation.scenarios import (
    battery_to_thrust_efficiency,
    get_default_scenarios,
    make_wind_disturbance,
)
from src.simulation.simulator import Simulator
from src.utils.config_loader import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-way scenario comparison on 5.0x platform")
    parser.add_argument(
        "--rapido",
        action="store_true",
        help="Fast smoke-test PSO budget (10 particles, 15 iters, 1 run)",
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_cfg = cfg["baseline"]
    sim_cfg = cfg["simulation"]
    cost_weights = tuple(cfg["cost_weights"])
    # Mild effort weight during disturbed maneuver benchmark so disturbance-
    # rejection authority is not over-penalized while preventing bang-bang gains.
    effort_weight = 0.02

    if args.rapido:
        pso_config = PSOConfig(swarm_size=10, max_iterations=15, num_runs=1)
    else:
        pso_config = PSOConfig(swarm_size=25, max_iterations=40, num_runs=5)

    baseline_gains, baseline_source, scaling_mode = load_baseline_gains(prefer_budget="full")

    os.makedirs(args.output, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.output, f"comparison_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 72)
    print("FOUR-WAY SCENARIO COMPARISON (5.0x Platform, E1-E5 with Operational Disturbances)")
    print("=" * 72)

    base_inertia = (base_cfg["Ixx"], base_cfg["Iyy"], base_cfg["Izz"])
    variants = generate_variants(
        base_mass=base_cfg["mass"],
        base_arm_length=base_cfg["arm_length"],
        size_factors=list(cfg["size_factors"]),
        base_inertia=base_inertia,
    )
    scenarios = get_default_scenarios()
    fuzzy = FuzzyAdaptiveScaler(implication=cfg.get("fuzzy", {}).get("implication", "mamdani"))

    target_factor = 5.0
    v = variants[target_factor]
    I_t = np.array([v["Ixx"], v["Iyy"], v["Izz"]])

    nom_params = QuadrotorParameters(
        mass=v["mass"],
        arm_length=v["arm_length"],
        Ixx=v["Ixx"],
        Iyy=v["Iyy"],
        Izz=v["Izz"],
        gravity=base_cfg["gravity"],
        friction=base_cfg["friction"],
    )
    nom_dyn = QuadrotorDynamics(nom_params)

    # Operational disturbance profile for realistic multi-maneuver comparison
    op_payload_pct = 15.0
    op_turbulence = 0.4
    op_battery = 0.85

    dist_dyn = nom_dyn.make_disturbed_copy(
        payload_pct=op_payload_pct,
        thrust_efficiency=battery_to_thrust_efficiency(op_battery),
    )
    wind_fn = make_wind_disturbance(
        turbulence=op_turbulence,
        nominal_mass=nom_params.nominal_mass,
        arm_length=nom_params.arm_length,
        gravity=nom_params.gravity,
        seed=1234,
    )

    sim_dist = Simulator(
        dist_dyn,
        t_span=(sim_cfg["t_start"], sim_cfg["t_end"]),
        n_points=sim_cfg["n_points"],
        tol_settling=sim_cfg["tol_settling"],
        cost_weights=cost_weights,
        effort_weight=effort_weight,
        method=sim_cfg.get("method", "RK4"),
    )

    scaler = ScalingLaw(
        base_cfg["mass"],
        base_cfg["arm_length"],
        np.array(base_inertia),
        mode=scaling_mode,
    )
    scaled_gains = scaler.scale_gains(
        baseline_gains, v["mass"], v["arm_length"], target_inertia=I_t
    )

    bounds_5x = PSOBounds.scaled_for(
        target_mass=v["mass"],
        target_arm_length=v["arm_length"],
        target_inertia=I_t,
        base_mass=base_cfg["mass"],
        base_arm_length=base_cfg["arm_length"],
        base_inertia=np.array(base_inertia),
        mode=scaling_mode,
    )

    scenario_fit_opt = []
    scenario_fit_static = []
    scenario_fit_fuzzy = []
    scenario_fit_unscaled = []

    for sc in scenarios:
        print(f"\n  Scenario {sc.code}: {sc.name}")

        # 1. Unscaled transfer (1.0x gains on 5.0x)
        fit_unscaled = sim_dist.simulate(
            baseline_gains, sc.reference, disturbance_fn=wind_fn
        ).fitness
        scenario_fit_unscaled.append(float(fit_unscaled))

        # 2. Static scaled transfer
        fit_static = sim_dist.simulate(
            scaled_gains, sc.reference, disturbance_fn=wind_fn
        ).fitness
        scenario_fit_static.append(float(fit_static))

        # 3. Real-time closed-loop Mamdani fuzzy adaptive
        gm = fuzzy.make_gain_modifier(
            base_gains=scaled_gains,
            payload_variation=op_payload_pct,
            turbulence_level=op_turbulence,
            battery_state=op_battery,
            reference=sc.reference,
        )
        fit_fuzzy = sim_dist.simulate(
            scaled_gains, sc.reference, gain_modifier=gm, disturbance_fn=wind_fn
        ).fitness
        scenario_fit_fuzzy.append(float(fit_fuzzy))

        # 4. Target-native per-scenario PSO re-optimization (vectorized batch)
        def batch_fitness_fn(G: np.ndarray, ref=sc.reference) -> np.ndarray:
            return sim_dist.simulate_batch(G, ref, disturbance_fn=wind_fn)

        opt = PSOOptimizer(pso_config, bounds_5x, batch_fitness_func=batch_fitness_fn)
        _, best_fit, _ = opt.optimize_multiple_runs(pso_config.num_runs)
        scenario_fit_opt.append(float(best_fit))

        print(
            f"    unscaled={fit_unscaled:.4f} | static={fit_static:.4f} | "
            f"fuzzy={fit_fuzzy:.4f} | re-opt={best_fit:.4f}"
        )

    json_path = os.path.join(out_dir, "comparison_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "target_factor": target_factor,
                "baseline_source": baseline_source,
                "scaling_mode": scaling_mode,
                "disturbance_profile": {
                    "payload_pct": op_payload_pct,
                    "turbulence": op_turbulence,
                    "battery": op_battery,
                },
                "scenarios": [s.code for s in scenarios],
                "scenario_names": [s.name for s in scenarios],
                "fit_unscaled": scenario_fit_unscaled,
                "fit_static": scenario_fit_static,
                "fit_fuzzy": scenario_fit_fuzzy,
                "fit_optimal": scenario_fit_opt,
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )
    print(f"\nSaved: {json_path}")

    fig_path = plot_scenario_breakdown(
        [f"{s.code}: {s.name}" for s in scenarios],
        scenario_fit_unscaled,
        scenario_fit_static,
        scenario_fit_fuzzy,
        scenario_fit_opt,
        output_path=os.path.join(out_dir, "fig3_scenarios.png"),
    )
    print(f"Figure 3: {fig_path}")
    print("\n" + "=" * 72)
    print("COMPARISON COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
