"""
Flight Scenarios & Physical Disturbance Generators
==================================================

Defines:
    - Canonical flight scenarios (E1–E5) used for PSO tuning and scaling
      validation across altitude, roll, pitch, and yaw axes.
    - Disturbance scenarios (D0–D7) covering payload additions, wind turbulence,
      LiPo battery voltage sag, and combined disturbances.
    - Physically grounded disturbance models:
        * Time-varying multi-frequency 3-D wind forces and gust torques
          (replacing static setpoint offsets).
        * LiPo battery voltage-sag thrust efficiency curve eta(B) ~ V^2
          (replacing artificial friction increases).

Author: Luis Adrian Silva Reyes
"""

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np


@dataclass
class Scenario:
    """A flight scenario with a reference command and optional disturbances."""

    name: str
    code: str
    reference: np.ndarray           # [z, phi, theta, psi]
    payload_pct: float = 0.0        # extra payload (% of nominal mass)
    turbulence: float = 0.0         # normalized turbulence intensity [0, 1]
    battery: float = 1.0            # normalized state of charge [0, 1]


def get_default_scenarios() -> List[Scenario]:
    """Return the five canonical scaling-analysis scenarios (E1–E5)."""
    return [
        Scenario(
            name="Stationary Takeoff",
            code="E1",
            reference=np.array([1.0, 0.0, 0.0, 0.0]),
        ),
        Scenario(
            name="Inclined Takeoff",
            code="E2",
            reference=np.array([1.5, 0.1, -0.1, 0.0]),
        ),
        Scenario(
            name="Transitional Climb",
            code="E3",
            reference=np.array([2.0, -0.2, 0.2, 0.0]),
        ),
        Scenario(
            name="Yaw-Controlled Takeoff",
            code="E4",
            reference=np.array([1.0, 0.0, 0.0, np.pi / 4]),
        ),
        Scenario(
            name="Multi-Axis Maneuver",
            code="E5",
            reference=np.array([0.5, -0.1, -0.1, -np.pi / 6]),
        ),
    ]


def get_disturbance_scenarios() -> List[Scenario]:
    """Return disturbance-focused scenarios (D0–D7) for fuzzy adaptive testing."""
    base = get_default_scenarios()[0]  # E1 reference: [1.0, 0, 0, 0]
    return [
        Scenario("Nominal", "D0", base.reference, payload_pct=0, turbulence=0.0, battery=1.0),
        Scenario("Payload +15%", "D1", base.reference, payload_pct=15, turbulence=0.0, battery=1.0),
        Scenario("Payload +30%", "D2", base.reference, payload_pct=30, turbulence=0.0, battery=1.0),
        Scenario("Moderate Wind", "D3", base.reference, payload_pct=0, turbulence=0.4, battery=1.0),
        Scenario("Strong Wind", "D4", base.reference, payload_pct=0, turbulence=0.8, battery=1.0),
        Scenario("Battery 50%", "D5", base.reference, payload_pct=0, turbulence=0.0, battery=0.5),
        Scenario("Battery 20%", "D6", base.reference, payload_pct=0, turbulence=0.0, battery=0.2),
        Scenario("Combined", "D7", base.reference, payload_pct=25, turbulence=0.6, battery=0.3),
    ]


def battery_to_thrust_efficiency(battery: float) -> float:
    """
    Map normalized battery state of charge B in [0, 1] to effective propulsion
    thrust efficiency eta(B) in [0.68, 1.0].

    Physically, a LiPo cell drops from ~4.2 V (full, B=1.0) to ~3.47 V
    (depleted, B=0.0). Because rotor thrust scales with voltage squared
    (T ~ omega^2 ~ V^2), available thrust scales as (V / V_full)^2:
        B = 1.0 -> eta = 1.000
        B = 0.5 -> eta = 0.834
        B = 0.2 -> eta = 0.742
        B = 0.0 -> eta = 0.683
    """
    b = float(np.clip(battery, 0.0, 1.0))
    v_ratio = 0.826 + 0.174 * b  # 3.47 V to 4.20 V normalized
    return float(v_ratio ** 2)


def make_wind_disturbance(
    turbulence: float,
    nominal_mass: float,
    arm_length: float,
    gravity: float = 9.81,
    seed: int = 1234,
) -> Callable[[float, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Build a deterministic, smooth, multi-frequency 3-D wind gust generator.

    Produces a callable ``disturbance_fn(t, state) -> (forces, torques)`` where:
        - Vertical/lateral gusts combine a steady downdraft/crosswind bias
          with a Dryden-inspired sum of incommensurate sinusoids (0.3–2.5 Hz).
        - Force magnitude scales with aerodynamic frontal area / vehicle weight
          so turbulence severity ``turbulence in [0, 1]`` creates comparable
          relative authority stress across 0.5x to 5.0x platforms.
        - Rotational gust torques perturb roll, pitch, and yaw axes.
    """
    turb = float(np.clip(turbulence, 0.0, 1.0))
    if turb <= 0.0:
        zero = np.zeros(3, dtype=float)
        return lambda t, state: (zero, zero)

    rng = np.random.default_rng(seed)
    # 4 harmonics per channel (3 forces + 3 torques)
    freqs = np.array([0.45, 1.15, 2.30, 3.70], dtype=float) * 2.0 * np.pi
    phases_f = rng.uniform(0.0, 2.0 * np.pi, size=(3, len(freqs)))
    phases_t = rng.uniform(0.0, 2.0 * np.pi, size=(3, len(freqs)))
    amps = np.array([0.45, 0.30, 0.15, 0.10], dtype=float)

    weight = nominal_mass * gravity
    # Force amplitude: up to ~25% of vehicle weight in strong gusts (turb=1.0)
    f_scale = turb * 0.25 * weight
    # Torque amplitude: up to ~8% of (l * weight) in roll/pitch, 3% in yaw
    tau_scale = np.array(
        [
            turb * 0.08 * arm_length * weight,
            turb * 0.08 * arm_length * weight,
            turb * 0.03 * arm_length * weight,
        ],
        dtype=float,
    )

    # Steady vertical downdraft bias + zero-mean lateral gusts
    f_bias = np.array([0.0, 0.0, -0.35 * f_scale], dtype=float)

    def disturbance_fn(t: float, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Smooth ramp-in over first 0.2 s avoids unphysical t=0 impulse
        env = min(1.0, t / 0.2) if t >= 0.0 else 0.0
        osc_f = np.sin(freqs[None, :] * t + phases_f) @ amps
        osc_t = np.sin(freqs[None, :] * t + phases_t) @ amps

        forces = env * (f_bias + f_scale * osc_f)
        torques = env * (tau_scale * osc_t)
        return forces, torques

    return disturbance_fn
