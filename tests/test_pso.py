"""Tests for the PSO optimizer and axis-specific scaling laws."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.optimization.pso_optimizer import PSOBounds, PSOConfig, PSOOptimizer
from src.scaling.scaling_laws import ScalingLaw, generate_variants


def sphere(x):
    return float(np.sum((x - 3.0) ** 2))


def sphere_batch(X):
    return np.sum((X - 3.0) ** 2, axis=1)


def test_pso_finds_sphere_minimum():
    config = PSOConfig(swarm_size=20, max_iterations=40, num_runs=1)
    bounds = PSOBounds(lower=np.full(12, -10.0), upper=np.full(12, 10.0))
    opt = PSOOptimizer(config, bounds, fitness_func=sphere)
    best_pos, best_fit, conv = opt.optimize(seed=0)
    assert best_fit < 5.0
    assert len(conv) == config.max_iterations + 1


def test_pso_batch_matches_scalar_fitness():
    config = PSOConfig(swarm_size=15, max_iterations=25, num_runs=1)
    bounds = PSOBounds(lower=np.full(12, -5.0), upper=np.full(12, 5.0))
    opt_scalar = PSOOptimizer(config, bounds, fitness_func=sphere)
    opt_batch = PSOOptimizer(config, bounds, batch_fitness_func=sphere_batch)

    p1, f1, _ = opt_scalar.optimize(seed=123)
    p2, f2, _ = opt_batch.optimize(seed=123)
    assert np.allclose(p1, p2, atol=1e-12)
    assert abs(f1 - f2) < 1e-12


def test_pso_respects_bounds():
    config = PSOConfig(swarm_size=10, max_iterations=10, num_runs=1)
    bounds = PSOBounds()
    opt = PSOOptimizer(config, bounds, fitness_func=sphere)
    best_pos, _, _ = opt.optimize(seed=0)
    assert np.all(best_pos >= bounds.lower)
    assert np.all(best_pos <= bounds.upper)


def test_multiple_runs_returns_best():
    config = PSOConfig(swarm_size=10, max_iterations=15)
    bounds = PSOBounds(lower=np.full(12, -5.0), upper=np.full(12, 5.0))
    opt = PSOOptimizer(config, bounds, fitness_func=sphere)
    best_pos, best_fit, conv_list = opt.optimize_multiple_runs(num_runs=3)
    assert len(conv_list) == 3
    assert best_fit <= min(c[-1] for c in conv_list) + 1e-9


def test_scaled_bounds_grow_for_large_platform():
    b1 = PSOBounds()
    v5 = generate_variants()[5.0]
    b5 = PSOBounds.scaled_for(
        v5["mass"], v5["arm_length"], np.array([v5["Ixx"], v5["Iyy"], v5["Izz"]])
    )
    # Altitude scales by 5.0, roll/pitch by 5^(4/3), yaw by 5^(5/3)
    assert np.isclose(b5.upper[0] / b1.upper[0], 5.0, rtol=1e-6)
    assert np.isclose(b5.upper[3] / b1.upper[3], 5.0 ** (4.0 / 3.0), rtol=1e-6)
    assert np.isclose(b5.upper[9] / b1.upper[9], 5.0 ** (5.0 / 3.0), rtol=1e-6)


def test_scaling_law_recovers_exact_theoretical_exponents():
    """Verify ScalingLaw multipliers & univariate regression recover exact exponents."""
    variants = generate_variants()
    base = np.ones(12, dtype=float)
    factors = [0.5, 1.0, 2.0, 5.0]
    masses = [variants[f]["mass"] for f in factors]

    for mode in ("dynamic", "froude", "uniform_froude"):
        scaler = ScalingLaw(1.0, 0.25, mode=mode)
        gains_list = [
            scaler.scale_gains(
                base,
                variants[f]["mass"],
                variants[f]["arm_length"],
                target_inertia=np.array(
                    [variants[f]["Ixx"], variants[f]["Iyy"], variants[f]["Izz"]]
                ),
            )
            for f in factors
        ]
        fitted = scaler.compute_exponents(gains_list, masses)
        theo = ScalingLaw.theoretical_exponents(mode)
        for name, expected_b in theo.items():
            assert abs(fitted[name]["mass_exponent"] - expected_b) < 1e-6
            assert fitted[name]["r_squared"] > 0.999999
