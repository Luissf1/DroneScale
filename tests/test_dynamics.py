"""Tests for 6-DOF quadrotor dynamics, augmented ODE simulator, and disturbance physics."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dynamics.quadrotor_model import QuadrotorDynamics, QuadrotorParameters
from src.simulation.scenarios import (
    battery_to_thrust_efficiency,
    get_default_scenarios,
    make_wind_disturbance,
)
from src.simulation.simulator import Simulator


def test_default_parameters_are_positive():
    params = QuadrotorParameters()
    assert params.mass > 0
    assert params.nominal_mass == params.mass
    assert params.arm_length > 0
    assert params.Ixx > 0 and params.Iyy > 0 and params.Izz > 0


def test_derivatives_return_correct_shape():
    params = QuadrotorParameters()
    dyn = QuadrotorDynamics(params)
    state = np.zeros(12)
    controls = np.array([params.mass * params.gravity, 0.0, 0.0, 0.0])
    dstate = dyn.derivatives(0.0, state, controls)
    assert dstate.shape == (12,)


def test_hover_derivative_has_no_vertical_acceleration():
    """At hover with U1 = m*g, vertical acceleration should be ~0."""
    params = QuadrotorParameters()
    dyn = QuadrotorDynamics(params)
    state = np.zeros(12)
    controls = np.array([params.mass * params.gravity, 0.0, 0.0, 0.0])
    dstate = dyn.derivatives(0.0, state, controls)
    assert abs(dstate[8]) < 1e-9


def test_scaled_copy_preserves_geometric_similarity():
    params = QuadrotorParameters()
    dyn = QuadrotorDynamics(params)
    dyn2 = dyn.make_scaled_copy(8.0)
    # Arm length scales as 8^(1/3) = 2; inertia scales as 8^(5/3) = 32
    assert abs(dyn2.params.arm_length - 2.0 * params.arm_length) < 1e-9
    assert abs(dyn2.params.mass - 8.0) < 1e-9
    assert abs(dyn2.params.Ixx - 32.0 * params.Ixx) < 1e-9
    assert abs(dyn2.params.Izz - 32.0 * params.Izz) < 1e-9


def test_control_effort_clipping_scales_with_size():
    params = QuadrotorParameters()
    dyn = QuadrotorDynamics(params)
    gains = np.full(12, 1e6)
    state = np.zeros(12)
    reference = np.array([1000.0, 10.0, 10.0, 10.0])
    controls, _, _ = dyn.compute_control_effort(state, gains, reference)
    assert 0.0 <= controls[0] <= params.u1_max + 1e-9
    assert abs(controls[1]) <= params.u2_max + 1e-9
    assert abs(controls[2]) <= params.u3_max + 1e-9
    assert abs(controls[3]) <= params.u4_max + 1e-9


def test_payload_does_not_inflate_motor_thrust_ceiling():
    """Adding payload must increase flight mass without inflating motor u1_max."""
    dyn = QuadrotorDynamics(QuadrotorParameters(mass=2.0, arm_length=0.315))
    loaded = dyn.make_disturbed_copy(payload_pct=30.0)
    assert abs(loaded.params.mass - 2.6) < 1e-9
    assert abs(loaded.params.nominal_mass - 2.0) < 1e-9
    assert abs(loaded.params.u1_max - dyn.params.u1_max) < 1e-9


def test_simulator_rk4_matches_rk45_augmented_ode():
    """Fixed-step RK4 and adaptive RK45 must agree closely on the pure 16-state ODE."""
    dyn = QuadrotorDynamics(QuadrotorParameters())
    gains = np.array([10.0, 1.5, 4.0, 5.0, 0.2, 1.5, 5.0, 0.2, 1.5, 4.0, 0.1, 1.2])
    ref = np.array([1.5, 0.1, -0.1, 0.2])

    sim_rk4 = Simulator(dyn, method="RK4")
    sim_rk45 = Simulator(dyn, method="RK45")

    r4 = sim_rk4.simulate(gains, ref)
    r45 = sim_rk45.simulate(gains, ref)

    assert np.max(np.abs(r4.X - r45.X)) < 1e-3
    assert abs(r4.fitness - r45.fitness) < 1e-3


def test_simulator_batch_matches_single_rk4():
    """Vectorized simulate_batch() must reproduce simulate(method='RK4') identically."""
    dyn = QuadrotorDynamics(QuadrotorParameters())
    sim = Simulator(dyn, method="RK4")
    ref = np.array([1.5, 0.1, -0.1, 0.3])

    rng = np.random.default_rng(7)
    gains_batch = np.column_stack([
        rng.uniform(4.0, 14.0, 6),
        rng.uniform(0.2, 2.0, 6),
        rng.uniform(1.5, 5.0, 6),
        rng.uniform(2.0, 8.0, 6),
        rng.uniform(0.05, 0.5, 6),
        rng.uniform(0.5, 2.0, 6),
        rng.uniform(2.0, 8.0, 6),
        rng.uniform(0.05, 0.5, 6),
        rng.uniform(0.5, 2.0, 6),
        rng.uniform(2.0, 8.0, 6),
        rng.uniform(0.05, 0.5, 6),
        rng.uniform(0.5, 2.0, 6),
    ])

    batch_fits = sim.simulate_batch(gains_batch, ref)
    single_fits = np.array([sim.simulate(g, ref, method="RK4").fitness for g in gains_batch])

    assert np.allclose(batch_fits, single_fits, atol=1e-10)


def test_fitness_responds_to_attitude_and_yaw_gains():
    """Multi-axis cost function must penalize poor roll/pitch/yaw tracking."""
    dyn = QuadrotorDynamics(QuadrotorParameters())
    sim = Simulator(dyn)
    scenarios = get_default_scenarios()

    good = np.array([10.0, 1.5, 4.0, 6.0, 0.2, 1.5, 6.0, 0.2, 1.5, 4.0, 0.1, 1.2])
    bad_yaw = good.copy()
    bad_yaw[9:12] = [0.05, 0.0, 0.01]  # crippled yaw controller

    # E4 is Yaw-Controlled Takeoff ([1.0, 0, 0, pi/4])
    f_good = sim.simulate(good, scenarios[3].reference).fitness
    f_bad = sim.simulate(bad_yaw, scenarios[3].reference).fitness
    assert f_bad > f_good + 0.05


def test_wind_and_battery_physics():
    eta_full = battery_to_thrust_efficiency(1.0)
    eta_low = battery_to_thrust_efficiency(0.2)
    assert abs(eta_full - 1.0) < 1e-6
    assert 0.65 < eta_low < 0.80

    wind_fn = make_wind_disturbance(0.8, nominal_mass=1.0, arm_length=0.25)
    f, tau = wind_fn(1.5, np.zeros(12))
    assert f.shape == (3,) and tau.shape == (3,)
    assert np.linalg.norm(f) > 0.1 and np.linalg.norm(tau) > 0.01
