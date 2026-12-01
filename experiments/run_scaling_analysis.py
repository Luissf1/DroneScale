"""
Scaling Analysis Experiment
===========================

Runs joint multi-scenario PSO optimization across geometrically similar
quadrotor variants (0.5x, 1.0x, 2.0x, 5.0x) using size-scaled search bounds,
empirically extracts power-law scaling exponents across all 12 PID gains,
and validates zero-reoptimization gain transfer from the 1.0x baseline.

Key scientific guarantees:
    1. Configuration is loaded from ``config/default_config.yaml``.
    2. Each variant optimizes the JOINT 5-scenario (E1–E5) mean fitness
       directly, avoiding coordinate-wise averaging of separate local optima.
    3. Target search bounds scale physically via ``PSOBounds.scaled_for()``,
       preventing upper-bound trapping on 2.0x and 5.0x platforms.
    4. Evaluates exact axis-specific ``dynamic`` scaling alongside ``froude``
       and legacy ``uniform_froude`` ablations, reporting both 5-scenario
       mean fitness (Table 4) and E1-only fitness (aligned with Table 5/6).

Usage:
    python experiments/run_scaling_analysis.py
    python experiments/run_scaling_analysis.py --rapido
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np

# Allow running from the repository root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.analysis.metrics import compute_transfer_metrics, fit_power_law
from src.analysis.visualization import plot_kp_scaling, plot_performance_comparison
from src.dynamics.quadrotor_model import QuadrotorDynamics, QuadrotorParameters
from src.optimization.pso_optimizer import PSOBounds, PSOConfig, PSOOptimizer
from src.scaling.scaling_laws import GAIN_NAMES, ScalingLaw, generate_variants
from src.simulation.scenarios import Scenario, get_default_scenarios
from src.simulation.simulator import Simulator
from src.utils.config_loader import load_config


def build_joint_batch_fitness(
    simulator: Simulator,
    scenarios: List[Scenario],
):
    """
    Build a vectorized joint multi-scenario fitness function for PSO.

    Evaluates all particles across all canonical scenarios E1–E5 in a single
    combined NumPy RK4 pass via ``Simulator.simulate_batch_multi()``.
    """
    references = np.array([sc.reference for sc in scenarios], dtype=float)

    def batch_fitness(gains_batch: np.ndarray) -> np.ndarray:
        return simulator.simulate_batch_multi(gains_batch, references)

    return batch_fitness


def _run_single_pso_seed(worker_args: tuple) -> Tuple[np.ndarray, float, List[float]]:
    """Top-level picklable worker for running one seeded PSO trial in parallel."""
    (
        seed,
        params_dict,
        references,
        pso_cfg_dict,
        lower,
        upper,
        cost_weights,
        effort_weight,
        sim_cfg,
    ) = worker_args

    params = QuadrotorParameters(**params_dict)
    dynamics = QuadrotorDynamics(params)
    simulator = Simulator(
        dynamics,
        t_span=(sim_cfg["t_start"], sim_cfg["t_end"]),
        n_points=sim_cfg["n_points"],
        tol_settling=sim_cfg["tol_settling"],
        cost_weights=cost_weights,
        effort_weight=effort_weight,
        method=sim_cfg.get("method", "RK4"),
    )

    def batch_fn(gains_batch: np.ndarray) -> np.ndarray:
        return simulator.simulate_batch_multi(gains_batch, references)

    pso_cfg = PSOConfig(**pso_cfg_dict)
    bounds = PSOBounds(lower=lower, upper=upper)
    optimizer = PSOOptimizer(pso_cfg, bounds, batch_fitness_func=batch_fn)
    return optimizer.optimize(seed=seed)


def optimize_variant_joint(
    params: QuadrotorParameters,
    scenarios: List[Scenario],
    pso_config: PSOConfig,
    bounds: PSOBounds,
    cost_weights: Tuple[float, float, float, float],
    effort_weight: float,
    sim_cfg: dict,
    n_workers: int = 1,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """
    Run multi-seed joint PSO optimization for a single quadrotor variant.

    Executes the ``num_runs`` independent seeds in parallel when ``n_workers > 1``.
    """
    references = np.array([sc.reference for sc in scenarios], dtype=float)
    params_dict = {
        "mass": params.mass,
        "arm_length": params.arm_length,
        "Ixx": params.Ixx,
        "Iyy": params.Iyy,
        "Izz": params.Izz,
        "gravity": params.gravity,
        "friction": params.friction,
        "nominal_mass": params.nominal_mass,
    }
    pso_cfg_dict = {
        "swarm_size": pso_config.swarm_size,
        "max_iterations": pso_config.max_iterations,
        "inertia_max": pso_config.inertia_max,
        "inertia_min": pso_config.inertia_min,
        "cognitive_coeff": pso_config.cognitive_coeff,
        "social_coeff": pso_config.social_coeff,
        "velocity_max": pso_config.velocity_max,
        "num_runs": 1,
    }

    tasks = [
        (
            42 + run,
            params_dict,
            references,
            pso_cfg_dict,
            bounds.lower,
            bounds.upper,
            cost_weights,
            effort_weight,
            sim_cfg,
        )
        for run in range(pso_config.num_runs)
    ]

    if n_workers > 1 and pso_config.num_runs > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_run_single_pso_seed, tasks))
    else:
        results = [_run_single_pso_seed(t) for t in tasks]

    best_pos = None
    best_fit = float("inf")
    final_fits = []
    for pos, fit, conv in results:
        final_fits.append(float(fit))
        if fit < best_fit:
            best_fit = float(fit)
            best_pos = pos.copy()

    stats = {
        "best_fitness": float(best_fit),
        "mean_fitness": float(np.mean(final_fits)),
        "std_fitness": float(np.std(final_fits)),
        "num_runs": int(pso_config.num_runs),
    }
    return best_pos, float(best_fit), stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Quadrotor PID scaling analysis experiment")
    parser.add_argument(
        "--rapido",
        action="store_true",
        help="Fast smoke test with reduced PSO budget (12 particles, 20 iters, 3 runs)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to YAML config (defaults to config/default_config.yaml)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Root directory for timestamped experiment outputs",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="Number of parallel worker processes across PSO runs",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_cfg = cfg["baseline"]
    sim_cfg = cfg["simulation"]
    pso_raw = cfg["pso"]
    scaling_cfg = cfg.get("scaling", {})
    primary_mode = scaling_cfg.get("primary_mode", "dynamic")
    ablation_modes = scaling_cfg.get("ablation_modes", ["froude", "uniform_froude"])

    if args.rapido:
        pso_config = PSOConfig(swarm_size=12, max_iterations=20, num_runs=3)
        print("[RAPID MODE] Reduced PSO budget: 12 particles, 20 iterations, 3 runs")
    else:
        pso_config = PSOConfig(
            swarm_size=pso_raw["swarm_size"],
            max_iterations=pso_raw["max_iterations"],
            inertia_max=pso_raw["inertia_max"],
            inertia_min=pso_raw["inertia_min"],
            cognitive_coeff=pso_raw["cognitive_coeff"],
            social_coeff=pso_raw["social_coeff"],
            velocity_max=pso_raw["velocity_max"],
            num_runs=pso_raw["num_runs"],
        )

    cost_weights = tuple(cfg["cost_weights"])
    effort_weight = float(cfg.get("effort_weight", 0.05))
    size_factors = list(cfg["size_factors"])
    base_inertia = (base_cfg["Ixx"], base_cfg["Iyy"], base_cfg["Izz"])

    variants = generate_variants(
        base_mass=base_cfg["mass"],
        base_arm_length=base_cfg["arm_length"],
        size_factors=size_factors,
        base_inertia=base_inertia,
    )
    scenarios = get_default_scenarios()

    os.makedirs(args.output, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.output, f"scaling_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 72)
    print("SCALING ANALYSIS (Joint E1-E5 PSO with Physically Scaled Bounds)")
    print("=" * 72)
    t0_total = time.perf_counter()

    optimal_gains: Dict[float, np.ndarray] = {}
    run_stats: Dict[str, dict] = {}

    for factor, v in variants.items():
        t0 = time.perf_counter()
        print(
            f"\n[{factor}x] mass={v['mass']:.3f} kg, l={v['arm_length']:.3f} m, "
            f"Ixx={v['Ixx']:.4f}, Izz={v['Izz']:.4f}"
        )
        params = QuadrotorParameters(
            mass=v["mass"],
            arm_length=v["arm_length"],
            Ixx=v["Ixx"],
            Iyy=v["Iyy"],
            Izz=v["Izz"],
            gravity=base_cfg["gravity"],
            friction=base_cfg["friction"],
        )
        # Physically scaled search box prevents upper-bound clamping on 2x/5x
        bounds = PSOBounds.scaled_for(
            target_mass=v["mass"],
            target_arm_length=v["arm_length"],
            target_inertia=np.array([v["Ixx"], v["Iyy"], v["Izz"]]),
            base_mass=base_cfg["mass"],
            base_arm_length=base_cfg["arm_length"],
            base_inertia=np.array(base_inertia),
            mode=primary_mode,
        )

        gains, best_fit, stats = optimize_variant_joint(
            params,
            scenarios,
            pso_config,
            bounds,
            cost_weights,
            effort_weight,
            sim_cfg,
            n_workers=args.workers,
        )
        elapsed = time.perf_counter() - t0
        stats["elapsed_sec"] = round(elapsed, 2)
        optimal_gains[factor] = gains
        run_stats[str(factor)] = stats

        print(
            f"   Best E1-E5 fit = {best_fit:.4f} "
            f"(mean={stats['mean_fitness']:.4f} +/- {stats['std_fitness']:.4f}) "
            f"in {elapsed:.1f}s"
        )
        print(
            f"   Altitude: Kp={gains[0]:.3f}, Ki={gains[1]:.3f}, Kd={gains[2]:.3f} | "
            f"Roll Kp={gains[3]:.3f}, Pitch Kp={gains[6]:.3f}, Yaw Kp={gains[9]:.3f}"
        )

    # ------------------------------------------------------------------ #
    # Empirical scaling exponent extraction (all 4 platforms, no exclusions)
    # ------------------------------------------------------------------ #
    factors_sorted = sorted(variants.keys())
    masses = [variants[f]["mass"] for f in factors_sorted]
    gains_ordered = [optimal_gains[f] for f in factors_sorted]

    src = variants[1.0]
    src_inertia = np.array([src["Ixx"], src["Iyy"], src["Izz"]])
    scaler = ScalingLaw(src["mass"], src["arm_length"], src_inertia, mode=primary_mode)
    exponents = scaler.compute_exponents(gains_ordered, masses)

    kp_z = [optimal_gains[f][0] for f in factors_sorted]
    kd_z = [optimal_gains[f][2] for f in factors_sorted]
    kp_rp = [
        float(np.mean([optimal_gains[f][3], optimal_gains[f][6]]))
        for f in factors_sorted
    ]
    kp_psi = [optimal_gains[f][9] for f in factors_sorted]
    kp_att = [
        float(np.mean([optimal_gains[f][3], optimal_gains[f][6], optimal_gains[f][9]]))
        for f in factors_sorted
    ]

    fit_kp_z = fit_power_law(np.array(masses), np.array(kp_z))
    fit_kp_rp = fit_power_law(np.array(masses), np.array(kp_rp))
    fit_kp_psi = fit_power_law(np.array(masses), np.array(kp_psi))
    fit_kp_att = fit_power_law(np.array(masses), np.array(kp_att))

    print("\n" + "=" * 72)
    print("EMPIRICAL POWER-LAW EXPONENTS (All 4 Platforms: 0.5x, 1.0x, 2.0x, 5.0x)")
    print("=" * 72)
    print(f"  Kp (altitude):   b = {fit_kp_z['b']:.3f}  (theory dynamic=1.000, froude=0.667)  R^2 = {fit_kp_z['r_squared']:.4f}")
    print(f"  Kp (roll/pitch): b = {fit_kp_rp['b']:.3f}  (theory dynamic=1.333, froude=1.000)  R^2 = {fit_kp_rp['r_squared']:.4f}")
    print(f"  Kp (yaw):        b = {fit_kp_psi['b']:.3f}  (theory dynamic=1.667, froude=1.333)  R^2 = {fit_kp_psi['r_squared']:.4f}")
    print(f"  Kp (att. avg):   b = {fit_kp_att['b']:.3f}                                        R^2 = {fit_kp_att['r_squared']:.4f}")

    # ------------------------------------------------------------------ #
    # Transfer evaluation (1.0x -> 0.5x, 2.0x, 5.0x)
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 72)
    print(f"TRANSFER EVALUATION (Primary mode: '{primary_mode}' + ablations)")
    print("=" * 72)

    src_gains = optimal_gains[1.0]
    transfer_results = []
    ablation_results: Dict[str, List[dict]] = {m: [] for m in ablation_modes}

    for target_factor in factors_sorted:
        if np.isclose(target_factor, 1.0):
            continue
        v_t = variants[target_factor]
        I_t = np.array([v_t["Ixx"], v_t["Iyy"], v_t["Izz"]])
        params_t = QuadrotorParameters(
            mass=v_t["mass"],
            arm_length=v_t["arm_length"],
            Ixx=v_t["Ixx"],
            Iyy=v_t["Iyy"],
            Izz=v_t["Izz"],
            gravity=base_cfg["gravity"],
            friction=base_cfg["friction"],
        )
        dyn_t = QuadrotorDynamics(params_t)
        sim_t = Simulator(
            dyn_t,
            t_span=(sim_cfg["t_start"], sim_cfg["t_end"]),
            n_points=sim_cfg["n_points"],
            tol_settling=sim_cfg["tol_settling"],
            cost_weights=cost_weights,
            effort_weight=effort_weight,
            method=sim_cfg.get("method", "RK4"),
        )

        # Evaluate E1-E5 individually so both E1-only and 5-scenario means are logged
        opt_per_sc = [sim_t.simulate(optimal_gains[target_factor], s.reference).fitness for s in scenarios]
        unscaled_per_sc = [sim_t.simulate(src_gains, s.reference).fitness for s in scenarios]

        scaled_gains = scaler.scale_gains(
            src_gains, v_t["mass"], v_t["arm_length"], target_inertia=I_t, mode=primary_mode
        )
        scaled_per_sc = [sim_t.simulate(scaled_gains, s.reference).fitness for s in scenarios]

        fit_opt = float(np.mean(opt_per_sc))
        fit_unscaled = float(np.mean(unscaled_per_sc))
        fit_scaled = float(np.mean(scaled_per_sc))

        metrics = compute_transfer_metrics(fit_opt, fit_scaled, fit_unscaled)
        metrics["target_factor"] = float(target_factor)
        metrics["scaling_mode"] = primary_mode
        metrics["e1_fit_optimal"] = float(opt_per_sc[0])
        metrics["e1_fit_scaled"] = float(scaled_per_sc[0])
        metrics["e1_fit_unscaled"] = float(unscaled_per_sc[0])
        metrics["per_scenario_scaled"] = {
            s.code: float(f) for s, f in zip(scenarios, scaled_per_sc)
        }
        metrics["per_scenario_optimal"] = {
            s.code: float(f) for s, f in zip(scenarios, opt_per_sc)
        }
        transfer_results.append(metrics)

        print(
            f"\n[{target_factor}x] E1-E5 mean: "
            f"opt={fit_opt:.4f}, scaled({primary_mode})={fit_scaled:.4f}, "
            f"unscaled={fit_unscaled:.4f} | "
            f"impr vs unscaled={metrics['improvement']:+.1f}%, "
            f"degr vs opt={metrics['degradation_scaled']:+.2f}%"
        )

        # Ablation modes (froude, uniform_froude)
        for ab_mode in ablation_modes:
            ab_gains = scaler.scale_gains(
                src_gains, v_t["mass"], v_t["arm_length"], target_inertia=I_t, mode=ab_mode
            )
            ab_fit = float(np.mean([sim_t.simulate(ab_gains, s.reference).fitness for s in scenarios]))
            ab_m = compute_transfer_metrics(fit_opt, ab_fit, fit_unscaled)
            ab_m["target_factor"] = float(target_factor)
            ab_m["scaling_mode"] = ab_mode
            ablation_results[ab_mode].append(ab_m)
            print(
                f"      ablation ({ab_mode:14s}): fit={ab_fit:.4f}, "
                f"impr={ab_m['improvement']:+.1f}%, degr={ab_m['degradation_scaled']:+.2f}%"
            )

    total_elapsed = time.perf_counter() - t0_total

    # ------------------------------------------------------------------ #
    # Save structured JSON artifact
    # ------------------------------------------------------------------ #
    serializable = {
        "scaling_mode": primary_mode,
        "optimal_gains": {str(k): v.tolist() for k, v in optimal_gains.items()},
        "gain_names": GAIN_NAMES,
        "run_stats": run_stats,
        "exponents": exponents,
        "summary_exponents": {
            "kp_altitude": fit_kp_z,
            "kp_roll_pitch": fit_kp_rp,
            "kp_yaw": fit_kp_psi,
            "kp_attitude_avg": fit_kp_att,
        },
        "transfer": transfer_results,
        "ablations": ablation_results,
        "pso_config": {
            "swarm_size": pso_config.swarm_size,
            "max_iterations": pso_config.max_iterations,
            "num_runs": pso_config.num_runs,
        },
        "total_elapsed_sec": round(total_elapsed, 2),
        "timestamp": datetime.now().isoformat(),
        "budget": "rapid" if args.rapido else "full",
    }

    json_path = os.path.join(out_dir, "scaling_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nSaved: {json_path} (total runtime: {total_elapsed:.1f}s)")

    # ------------------------------------------------------------------ #
    # Figures
    # ------------------------------------------------------------------ #
    fig1 = plot_kp_scaling(
        masses,
        kp_z,
        kp_rp,
        kd_z,
        kp_yaw=kp_psi,
        output_path=os.path.join(out_dir, "fig1_kp_scaling.png"),
        also_pdf=True,
    )
    print(f"Figure 1: {fig1}")

    target_names = [f"{r['target_factor']}x" for r in sorted(transfer_results, key=lambda x: x["target_factor"])]
    fit_unscaled_list = [r["fit_unscaled"] for r in sorted(transfer_results, key=lambda x: x["target_factor"])]
    fit_scaled_list = [r["fit_scaled"] for r in sorted(transfer_results, key=lambda x: x["target_factor"])]
    fit_opt_list = [r["fit_optimal"] for r in sorted(transfer_results, key=lambda x: x["target_factor"])]

    if target_names:
        fig2 = plot_performance_comparison(
            target_names,
            fit_unscaled_list,
            fit_scaled_list,
            fit_opt_list,
            output_path=os.path.join(out_dir, "fig2_performance.png"),
        )
        print(f"Figure 2: {fig2}")

    print("\n" + "=" * 72)
    print("SCALING ANALYSIS COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
