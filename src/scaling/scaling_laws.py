"""
Scaling Laws for PSO-Optimized PID Gains
========================================

Implements physically derived scaling laws for transferring 12-parameter
PID gains between geometrically similar quadrotor UAV platforms.

Under constant-density geometric similarity with mass factor lambda = m / m0:
    m  = lambda * m0
    l  = lambda^(1/3) * l0
    Ii = lambda^(5/3) * Ii0

Three scaling modes are supported for exact analysis and ablation studies:

1. ``dynamic`` (default — Exact Closed-Loop Dynamic Similarity / Fixed Bandwidth):
   Preserves identical closed-loop poles in wall-clock time across platforms
   under the Newton-Euler equations (m*z_ddot = U1, Ixx*phi_ddot = l*U2,
   Iyy*theta_ddot = l*U3, Izz*psi_ddot = U4):
       - Altitude (z):       Kp, Ki, Kd ~ m / m0                  = lambda^(1.000)
       - Roll / Pitch:       Kp, Ki, Kd ~ (I/l) / (I0/l0)         = lambda^(4/3) ~ 1.333
       - Yaw (psi):          Kp, Ki, Kd ~ Izz / Izz0              = lambda^(5/3) ~ 1.667

2. ``froude`` (Axis-Specific Froude / Gravitational-Timescale Similarity):
   Preserves identical dimensionless trajectories in gravitational time
   tau = sqrt(l / g) ~ lambda^(1/6):
       - Altitude (z):       Kp ~ lambda^(2/3), Ki ~ lambda^(1/2), Kd ~ lambda^(5/6)
       - Roll / Pitch:       Kp ~ lambda^(1.0), Ki ~ lambda^(5/6), Kd ~ lambda^(7/6)
       - Yaw (psi):          Kp ~ lambda^(4/3), Ki ~ lambda^(7/6), Kd ~ lambda^(3/2)

3. ``uniform_froude`` (Legacy Ablation):
   Applies the altitude Froude factors (m/l, m/l^(3/2), m/l^(1/2)) uniformly
   to all four axes. Retained for ablation comparison against axis-specific laws.

Author: Luis Adrian Silva Reyes
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


GAIN_NAMES: List[str] = [
    "Kp_z", "Ki_z", "Kd_z",
    "Kp_phi", "Ki_phi", "Kd_phi",
    "Kp_theta", "Ki_theta", "Kd_theta",
    "Kp_psi", "Ki_psi", "Kd_psi",
]


class ScalingLaw:
    """Implements PID gain transfer laws between quadrotor configurations."""

    VALID_MODES = ("dynamic", "froude", "uniform_froude")

    def __init__(
        self,
        source_mass: float,
        source_arm_length: float,
        source_inertia: Optional[np.ndarray] = None,
        mode: str = "dynamic",
    ):
        if source_mass <= 0 or source_arm_length <= 0:
            raise ValueError("Source mass and arm length must be positive.")
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {self.VALID_MODES}.")

        self.m0 = float(source_mass)
        self.l0 = float(source_arm_length)
        self.I0 = (
            np.asarray(source_inertia, dtype=float)
            if source_inertia is not None
            else np.array([0.1, 0.1, 0.2], dtype=float)
        )
        self.mode = mode

    # ------------------------------------------------------------------ #
    # Gain scaling multipliers
    # ------------------------------------------------------------------ #
    def get_multipliers(
        self,
        target_mass: float,
        target_arm_length: float,
        target_inertia: Optional[np.ndarray] = None,
        mode: Optional[str] = None,
    ) -> np.ndarray:
        """
        Return the 12-element multiplicative scaling vector from source to target.

        If ``target_inertia`` is omitted, geometric similarity I = I0 * (m/m0) * (l/l0)^2
        is used automatically.
        """
        active_mode = mode or self.mode
        if active_mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode '{active_mode}'.")

        m_ratio = float(target_mass) / self.m0
        l_ratio = float(target_arm_length) / self.l0

        if target_inertia is not None:
            I_t = np.asarray(target_inertia, dtype=float)
            I_ratios = I_t / self.I0
        else:
            # Geometric similarity: I ~ m * l^2
            I_scale = m_ratio * (l_ratio ** 2)
            I_ratios = np.array([I_scale, I_scale, I_scale], dtype=float)

        # Effective inertia-to-lever-arm plant ratios per axis:
        #   z:     m / m0
        #   phi:   (Ixx / l) / (Ixx0 / l0)
        #   theta: (Iyy / l) / (Iyy0 / l0)
        #   psi:   Izz / Izz0
        axis_plant_ratios = np.array(
            [
                m_ratio,
                I_ratios[0] / l_ratio,
                I_ratios[1] / l_ratio,
                I_ratios[2],
            ],
            dtype=float,
        )

        # Time-scaling factor tau_ratio = tau / tau0:
        #   dynamic: tau_ratio = 1.0 (fixed wall-clock closed-loop bandwidth)
        #   froude:  tau_ratio = sqrt(l / l0) (gravitational Froude timescale)
        if active_mode == "dynamic":
            kp_t, ki_t, kd_t = 1.0, 1.0, 1.0
        elif active_mode == "froude":
            tau_ratio = np.sqrt(l_ratio)
            kp_t = 1.0 / (tau_ratio ** 2)   # = 1 / l_ratio
            ki_t = 1.0 / (tau_ratio ** 3)   # = 1 / l_ratio^(3/2)
            kd_t = 1.0 / tau_ratio          # = 1 / l_ratio^(1/2)
        else:
            # Legacy uniform_froude: altitude Froude factors applied to every axis
            axis_plant_ratios = np.full(4, m_ratio, dtype=float)
            tau_ratio = np.sqrt(l_ratio)
            kp_t = 1.0 / (tau_ratio ** 2)
            ki_t = 1.0 / (tau_ratio ** 3)
            kd_t = 1.0 / tau_ratio

        multipliers = np.empty(12, dtype=float)
        for axis in range(4):
            idx = axis * 3
            p_ratio = axis_plant_ratios[axis]
            multipliers[idx] = p_ratio * kp_t
            multipliers[idx + 1] = p_ratio * ki_t
            multipliers[idx + 2] = p_ratio * kd_t

        return multipliers

    def scale_gains(
        self,
        gains: np.ndarray,
        target_mass: float,
        target_arm_length: float,
        target_inertia: Optional[np.ndarray] = None,
        mode: Optional[str] = None,
    ) -> np.ndarray:
        """Scale a 12-element PID gain vector from source to target quadrotor."""
        g_arr = np.asarray(gains, dtype=float)
        mult = self.get_multipliers(
            target_mass, target_arm_length, target_inertia=target_inertia, mode=mode
        )
        return g_arr * mult

    # ------------------------------------------------------------------ #
    # Analytical theoretical exponents (under geometric similarity)
    # ------------------------------------------------------------------ #
    @classmethod
    def theoretical_exponents(cls, mode: str = "dynamic") -> Dict[str, float]:
        """
        Return the exact theoretical mass exponent alpha in K ~ m^alpha
        for every PID gain under geometric similarity (l ~ m^(1/3), I ~ m^(5/3)).
        """
        if mode == "dynamic":
            exps = [
                1.0, 1.0, 1.0,                 # Altitude: m^1
                4.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0,  # Roll: m^(4/3)
                4.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0,  # Pitch: m^(4/3)
                5.0 / 3.0, 5.0 / 3.0, 5.0 / 3.0,  # Yaw: m^(5/3)
            ]
        elif mode == "froude":
            exps = [
                2.0 / 3.0, 1.0 / 2.0, 5.0 / 6.0,   # Altitude
                1.0, 5.0 / 6.0, 7.0 / 6.0,         # Roll
                1.0, 5.0 / 6.0, 7.0 / 6.0,         # Pitch
                4.0 / 3.0, 7.0 / 6.0, 3.0 / 2.0,   # Yaw
            ]
        elif mode == "uniform_froude":
            exps = [2.0 / 3.0, 1.0 / 2.0, 5.0 / 6.0] * 4
        else:
            raise ValueError(f"Unsupported mode '{mode}'.")

        return {name: float(val) for name, val in zip(GAIN_NAMES, exps)}

    # ------------------------------------------------------------------ #
    # Empirical exponents from experimental data
    # ------------------------------------------------------------------ #
    def compute_exponents(
        self,
        gains_list: List[np.ndarray],
        masses: List[float],
        lengths: Optional[List[float]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Fit univariate power laws K = c * m^b via log-log least squares.

        Note: Under geometric similarity l ~ m^(1/3), log(m) and log(l) are
        exactly collinear, so a 2-variable regression on [1, log(m), log(l)]
        is rank-deficient. Fitting the well-posed univariate law log(K) = a + b*log(m)
        recovers the exact effective mass exponent b.
        """
        masses_arr = np.asarray(masses, dtype=float)
        gains_array = np.asarray(gains_list, dtype=float)
        log_m = np.log(np.maximum(masses_arr, 1e-12))

        theo_dyn = self.theoretical_exponents("dynamic")
        theo_froude = self.theoretical_exponents("froude")

        results: Dict[str, Dict[str, float]] = {}
        for i, name in enumerate(GAIN_NAMES):
            y = np.log(np.maximum(gains_array[:, i], 1e-12))
            b, log_a = np.polyfit(log_m, y, 1)
            y_pred = log_a + b * log_m
            ss_res = float(np.sum((y - y_pred) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
            results[name] = {
                "constant": float(np.exp(log_a)),
                "mass_exponent": float(b),
                "r_squared": float(r2),
                "theoretical_dynamic": theo_dyn[name],
                "theoretical_froude": theo_froude[name],
            }
        return results


# ---------------------------------------------------------------------- #
# Variant generation
# ---------------------------------------------------------------------- #
def generate_variants(
    base_mass: float = 1.0,
    base_arm_length: float = 0.25,
    size_factors: Optional[List[float]] = None,
    base_inertia: Tuple[float, float, float] = (0.1, 0.1, 0.2),
) -> Dict[float, Dict[str, float]]:
    """
    Generate geometrically similar quadrotor variants across mass scale factors.

    For each factor lambda:
        m   = base_mass * lambda
        l   = base_arm_length * lambda^(1/3)
        Iii = base_Iii * lambda^(5/3)
    """
    if size_factors is None:
        size_factors = [0.5, 1.0, 2.0, 5.0]

    Ixx0, Iyy0, Izz0 = base_inertia
    variants: Dict[float, Dict[str, float]] = {}
    for factor in size_factors:
        mass = base_mass * factor
        arm_length = base_arm_length * (factor ** (1.0 / 3.0))
        inertia_scale = factor ** (5.0 / 3.0)
        variants[factor] = {
            "mass": float(mass),
            "arm_length": float(arm_length),
            "Ixx": float(Ixx0 * inertia_scale),
            "Iyy": float(Iyy0 * inertia_scale),
            "Izz": float(Izz0 * inertia_scale),
        }
    return variants
