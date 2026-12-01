"""
Type-1 Mamdani Fuzzy Adaptive Scaling System
============================================

Implements a 4-input, 3-output, 81-rule Type-1 Mamdani Fuzzy Inference System
(FIS) that computes real-time multiplicative PID gain corrections
(alpha_p, alpha_i, alpha_d) in [0.5, 2.0] based on:
    1. Payload variation  Delta_m in [0, 50] % above nominal mass
    2. Turbulence level   W       in [0, 1]  normalized wind intensity
    3. Battery state      B       in [0, 1]  normalized state of charge (1 = full)
    4. Error dynamics     E       in [0, 1]  live normalized tracking error / rate

Key improvements over the initial prototype:
    - Smooth Gaussian shoulder membership functions (``ShoulderMF``) at domain
      boundaries ensure full membership (mu = 1.0) at extreme operating states
      such as nominal hover (Delta_m = 0, W = 0, B = 1.0, E = 0) and severe
      disturbances.
    - Complete, physically monotonic 81-rule base replacing the 66 flat
      default rules and fixing the nominal rule so nominal conditions map to
      exact identity (alpha_p = alpha_i = alpha_d = 1.0) instead of slashing
      gains to 0.81.
    - Strict Mamdani min-clipping implication (``implication='mamdani'``,
      default) with optional Larsen product implication (``'larsen'``).
    - Smooth nominal dead-zone guaranteeing zero performance degradation under
      undisturbed nominal flight while delivering rapid real-time gain boosting
      under payload, turbulence, and battery-sag disturbances.
    - Fast precomputed output-MF grid for low-overhead closed-loop execution
      inside ODE integration via ``make_gain_modifier()``.

Author: Luis Adrian Silva Reyes
"""

from typing import Callable, Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------- #
# Membership functions
# ---------------------------------------------------------------------- #
class FuzzyMembershipFunction:
    """Abstract base class for Type-1 fuzzy membership functions."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class GaussianMF(FuzzyMembershipFunction):
    """Symmetric Gaussian membership function exp(-0.5 * ((x - mean)/sigma)^2)."""

    def __init__(self, mean: float, sigma: float):
        if sigma <= 0:
            raise ValueError("sigma must be positive.")
        self.mean = float(mean)
        self.sigma = float(sigma)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        return np.exp(-0.5 * ((x_arr - self.mean) / self.sigma) ** 2)

    def __repr__(self) -> str:
        return f"GaussianMF(mean={self.mean}, sigma={self.sigma})"


class ShoulderMF(FuzzyMembershipFunction):
    """
    Smooth one-sided Gaussian shoulder membership function.

    - ``side='left'``:  equals 1.0 for x <= core, decays smoothly as Gaussian for x > core.
    - ``side='right'``: equals 1.0 for x >= core, decays smoothly as Gaussian for x < core.

    Prevents membership collapse at domain boundaries (e.g., B = 1.0 or E = 0.0).
    """

    def __init__(self, core: float, sigma: float, side: str = "left"):
        if sigma <= 0:
            raise ValueError("sigma must be positive.")
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'.")
        self.core = float(core)
        self.sigma = float(sigma)
        self.side = side

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        gauss = np.exp(-0.5 * ((x_arr - self.core) / self.sigma) ** 2)
        if self.side == "left":
            return np.where(x_arr <= self.core, 1.0, gauss)
        return np.where(x_arr >= self.core, 1.0, gauss)

    def __repr__(self) -> str:
        return f"ShoulderMF(core={self.core}, sigma={self.sigma}, side='{self.side}')"


class TriangularMF(FuzzyMembershipFunction):
    """Triangular membership function defined by vertices (a < b < c)."""

    def __init__(self, a: float, b: float, c: float):
        if not (a < b < c):
            raise ValueError("Require a < b < c.")
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        left = np.where(
            (x_arr >= self.a) & (x_arr <= self.b),
            (x_arr - self.a) / (self.b - self.a),
            0.0,
        )
        right = np.where(
            (x_arr >= self.b) & (x_arr <= self.c),
            (self.c - x_arr) / (self.c - self.b),
            0.0,
        )
        return np.maximum(left, right)

    def __repr__(self) -> str:
        return f"TriangularMF({self.a}, {self.b}, {self.c})"


# ---------------------------------------------------------------------- #
# Type-1 Mamdani Fuzzy Adaptive Scaler
# ---------------------------------------------------------------------- #
class FuzzyAdaptiveScaler:
    """
    Type-1 Mamdani fuzzy inference system for real-time PID gain adaptation.

    Inputs (clipped to their physical domains):
        - payload_variation: [0, 50] percentage above nominal mass
        - turbulence_level:  [0, 1]  normalized wind turbulence intensity
        - battery_state:     [0, 1]  normalized state of charge (1.0 = full)
        - error_dynamics:    [0, 1]  live normalized tracking error / rate

    Outputs (multiplicative gain correction factors in [0.5, 2.0]):
        - alpha_p: proportional gain multiplier
        - alpha_i: integral gain multiplier
        - alpha_d: derivative gain multiplier
    """

    def __init__(
        self,
        implication: str = "mamdani",
        use_deadzone: bool = True,
        integral_time_gain: float = 0.45,
        grid_points: int = 151,
    ) -> None:
        if implication not in ("mamdani", "larsen"):
            raise ValueError("implication must be 'mamdani' or 'larsen'.")
        self.implication = implication
        self.use_deadzone = use_deadzone
        self.integral_time_gain = float(integral_time_gain)

        self._init_membership_functions()
        self._init_rule_base()

        # Precompute output MF evaluations on the universe of discourse [0.5, 2.0]
        # for fast closed-loop centroid defuzzification during ODE integration.
        self._x_grid = np.linspace(0.5, 2.0, grid_points)
        self._out_grid: Dict[str, np.ndarray] = {
            name: mf(self._x_grid) for name, mf in self.output_mfs.items()
        }

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #
    def _init_membership_functions(self) -> None:
        """Initialize boundary-complete input MFs and triangular output MFs."""
        # Payload variation (% above nominal mass, domain [0, 50])
        self.payload_mfs: Dict[str, FuzzyMembershipFunction] = {
            "light": ShoulderMF(core=2.0, sigma=5.0, side="left"),
            "medium": GaussianMF(mean=15.0, sigma=5.0),
            "heavy": ShoulderMF(core=30.0, sigma=7.0, side="right"),
        }

        # Turbulence level (normalized [0, 1])
        self.turbulence_mfs: Dict[str, FuzzyMembershipFunction] = {
            "calm": ShoulderMF(core=0.05, sigma=0.11, side="left"),
            "moderate": GaussianMF(mean=0.40, sigma=0.12),
            "strong": ShoulderMF(core=0.75, sigma=0.14, side="right"),
        }

        # Battery state of charge (normalized [0, 1], 1.0 = full)
        self.battery_mfs: Dict[str, FuzzyMembershipFunction] = {
            "low": ShoulderMF(core=0.20, sigma=0.11, side="left"),
            "medium": GaussianMF(mean=0.50, sigma=0.12),
            "high": ShoulderMF(core=0.90, sigma=0.10, side="right"),
        }

        # Live tracking error dynamics (normalized [0, 1])
        self.error_mfs: Dict[str, FuzzyMembershipFunction] = {
            "small": ShoulderMF(core=0.05, sigma=0.07, side="left"),
            "medium": GaussianMF(mean=0.30, sigma=0.10),
            "large": ShoulderMF(core=0.65, sigma=0.14, side="right"),
        }

        # Output MFs for alpha_p, alpha_i, alpha_d on [0.5, 2.0]
        # Note: 'medium' is symmetric around 1.0 (exact identity centroid = 1.000).
        self.output_mfs: Dict[str, TriangularMF] = {
            "low": TriangularMF(0.50, 0.70, 0.90),
            "medium": TriangularMF(0.80, 1.00, 1.20),
            "high": TriangularMF(1.15, 1.45, 1.75),
            "very_high": TriangularMF(1.55, 1.85, 2.00),
        }

    def _init_rule_base(self) -> None:
        """
        Construct the complete, physically monotonic 81-rule Mamdani table.

        Every combination of (payload, turbulence, battery, error) is assigned
        physically motivated consequents (alpha_p, alpha_i, alpha_d):
            - Nominal (light, calm, high, small) -> (medium, medium, medium)
              yielding exact identity (1.0, 1.0, 1.0) with zero degradation.
            - Payload increases mass/inertia and creates steady gravity droop ->
              boosts Kp and Ki strongly, Kd moderately.
            - Low battery reduces thrust efficiency eta(B) and creates hover
              thrust deficit -> boosts Kp and Ki (compensating 1/eta), Kd moderately.
            - Wind turbulence injects continuous force/torque gusts -> boosts
              Kp and Kd strongly (stiffness + active damping), Ki moderately.
            - Large live error dynamics -> increases stiffness and damping
              during large transients, tapering smoothly back toward 1.0 near
              steady state.
        """
        p_sev = {"light": 0, "medium": 1, "heavy": 2}
        t_sev = {"calm": 0, "moderate": 1, "strong": 2}
        b_sev = {"high": 0, "medium": 1, "low": 2}
        e_sev = {"small": 0, "medium": 1, "large": 2}

        def score_to_term(score: int) -> str:
            if score <= 0:
                return "medium"
            if score <= 2:
                return "high"
            return "very_high"

        full_rules: List[Tuple[str, str, str, str, str, str, str]] = []
        for p in ("light", "medium", "heavy"):
            for t in ("calm", "moderate", "strong"):
                for b in ("low", "medium", "high"):
                    for e in ("small", "medium", "large"):
                        sp, st, sb, se = p_sev[p], t_sev[t], b_sev[b], e_sev[e]

                        if sp == 0 and st == 0 and sb == 0 and se == 0:
                            # Exact nominal identity rule
                            ap, ai, ad = "medium", "medium", "medium"
                        else:
                            # Kp: stiffness against payload, voltage sag, wind, and error
                            kp_score = sp + sb + st + (1 if se >= 1 else 0)
                            # Ki: integral rejection for steady-state droop (payload, battery,
                            # and strong wind downdraft bias — avoiding lag under moderate gusts)
                            ki_score = 2 * sp + 2 * sb + (1 if st == 2 else 0)
                            # Kd: active damping for turbulence, heavy inertia, and transient velocity
                            kd_score = 2 * st + (1 if sp >= 1 else 0) + (1 if sb == 2 else 0) + (1 if se >= 1 else 0)

                            ap = score_to_term(kp_score)
                            ai = score_to_term(ki_score)
                            ad = score_to_term(kd_score)

                        full_rules.append((p, t, b, e, ap, ai, ad))

        self.rules = full_rules

    # ------------------------------------------------------------------ #
    # Inference pipeline
    # ------------------------------------------------------------------ #
    def _fuzzify(self, inputs: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        """Compute membership degrees for all four scalar inputs."""
        return {
            "payload": {
                name: float(mf(np.array([inputs["payload"]]))[0])
                for name, mf in self.payload_mfs.items()
            },
            "turbulence": {
                name: float(mf(np.array([inputs["turbulence"]]))[0])
                for name, mf in self.turbulence_mfs.items()
            },
            "battery": {
                name: float(mf(np.array([inputs["battery"]]))[0])
                for name, mf in self.battery_mfs.items()
            },
            "error": {
                name: float(mf(np.array([inputs["error"]]))[0])
                for name, mf in self.error_mfs.items()
            },
        }

    def _infer(
        self, memberships: Dict[str, Dict[str, float]]
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate all 81 rules via min T-norm (AND) and max aggregation."""
        mp = memberships["payload"]
        mt = memberships["turbulence"]
        mb = memberships["battery"]
        me = memberships["error"]

        alpha_p_firing = {name: 0.0 for name in self.output_mfs}
        alpha_i_firing = {name: 0.0 for name in self.output_mfs}
        alpha_d_firing = {name: 0.0 for name in self.output_mfs}

        for p, t, b, e, ap, ai, ad in self.rules:
            firing = min(mp[p], mt[t], mb[b], me[e])
            if firing > 0.0:
                if firing > alpha_p_firing[ap]:
                    alpha_p_firing[ap] = firing
                if firing > alpha_i_firing[ai]:
                    alpha_i_firing[ai] = firing
                if firing > alpha_d_firing[ad]:
                    alpha_d_firing[ad] = firing

        return {
            "alpha_p": alpha_p_firing,
            "alpha_i": alpha_i_firing,
            "alpha_d": alpha_d_firing,
        }

    def _defuzzify(
        self, output_memberships: Dict[str, Dict[str, float]]
    ) -> Dict[str, float]:
        """
        Defuzzify aggregated output sets via centroid integration.

        Uses strict Mamdani min-clipping (``np.minimum(strength, mu(x))``) by
        default, or Larsen product scaling when ``self.implication == 'larsen'``.
        """
        x = self._x_grid
        results: Dict[str, float] = {}

        for output_name, firing in output_memberships.items():
            aggregated = np.zeros_like(x)
            for mf_name, strength in firing.items():
                if strength > 0.0:
                    if self.implication == "mamdani":
                        implied = np.minimum(strength, self._out_grid[mf_name])
                    else:
                        implied = strength * self._out_grid[mf_name]
                    aggregated = np.maximum(aggregated, implied)

            total = float(np.trapezoid(aggregated, x))
            if total > 1e-9:
                results[output_name] = float(np.trapezoid(x * aggregated, x) / total)
            else:
                results[output_name] = 1.0

        return results

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def compute_corrections(
        self,
        payload_variation: float,
        turbulence_level: float,
        battery_state: float,
        error_dynamics: float,
    ) -> Tuple[float, float, float]:
        """
        Compute adaptive gain correction factors (alpha_p, alpha_i, alpha_d).

        Under nominal undisturbed conditions (payload < 2%, turbulence < 0.05,
        battery > 0.95) with ``use_deadzone=True``, returns exact identity
        ``(1.0, 1.0, 1.0)`` when error is small, preventing spurious detuning.
        """
        p_val = float(np.clip(payload_variation, 0.0, 50.0))
        t_val = float(np.clip(turbulence_level, 0.0, 1.0))
        b_val = float(np.clip(battery_state, 0.0, 1.0))
        e_val = float(np.clip(error_dynamics, 0.0, 1.0))

        # Nominal disturbance-free guard: when operating under nominal physics,
        # static scaled PSO gains are already optimal, so keep identity (1, 1, 1).
        if self.use_deadzone and p_val < 2.0 and t_val < 0.05 and b_val > 0.95:
            if e_val < 0.15:
                return 1.0, 1.0, 1.0

        inputs = {
            "payload": p_val,
            "turbulence": t_val,
            "battery": b_val,
            "error": e_val,
        }
        memberships = self._fuzzify(inputs)
        output_memberships = self._infer(memberships)
        corrections = self._defuzzify(output_memberships)
        return corrections["alpha_p"], corrections["alpha_i"], corrections["alpha_d"]

    def apply_to_gains(
        self,
        gains: np.ndarray,
        payload_variation: float = 0.0,
        turbulence_level: float = 0.0,
        battery_state: float = 1.0,
        error_dynamics: float = 0.0,
    ) -> np.ndarray:
        """Apply fuzzy multiplicative + integral-time corrections to a 12-element PID vector."""
        alpha_p, alpha_i, alpha_d = self.compute_corrections(
            payload_variation, turbulence_level, battery_state, error_dynamics
        )
        return self._scale_gain_vector(
            gains, alpha_p, alpha_i, alpha_d, integral_time_gain=self.integral_time_gain
        )

    @staticmethod
    def _scale_gain_vector(
        gains: np.ndarray,
        alpha_p: float,
        alpha_i: float,
        alpha_d: float,
        integral_time_gain: float = 0.0,
    ) -> np.ndarray:
        """
        Apply fuzzy adaptation to 12-element PID gains:
            Kp_adapt = alpha_p * Kp_0                               (all 4 axes)
            Ki_z     = alpha_i * Ki_z0 + max(0, alpha_i - 1) * gamma_i * Kp_z0
            Ki_att   = alpha_i * Ki_att0                            (roll/pitch/yaw)
            Kd_adapt = alpha_d * Kd_0                               (all 4 axes)

        The additive inverse-integral-time term is applied to altitude (index 1)
        specifically because unmodeled payload mass and battery voltage sag create
        a steady-state vertical gravity droop along z, whereas rotational axes
        (roll, pitch, yaw) are torque-balanced and would suffer integral overshoot
        if given excess integral gain during attitude step maneuvers (E2-E5).
        """
        base = np.asarray(gains, dtype=float)
        corrected = base.copy()
        corrected[0::3] = base[0::3] * alpha_p
        corrected[1::3] = base[1::3] * alpha_i
        corrected[1] += max(0.0, alpha_i - 1.0) * integral_time_gain * base[0]
        corrected[2::3] = base[2::3] * alpha_d
        return corrected

    def make_gain_modifier(
        self,
        base_gains: np.ndarray,
        payload_variation: float = 0.0,
        turbulence_level: float = 0.0,
        battery_state: float = 1.0,
        reference: np.ndarray = None,
        history: List[Tuple[float, float, float, float]] = None,
    ) -> Callable[[float, np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        """
        Build a real-time closed-loop ``gain_modifier(t, state, errors, error_rates)``
        callback for ``Simulator.simulate()``.

        Computes the live normalized error-dynamics index E(t) in [0, 1] directly
        from the instantaneous multi-axis tracking error and error rate:
            E(t) = clip(0.7 * ||e_norm(t)||_rms + 0.3 * ||de_norm(t)||_rms, 0, 1)

        Under nominal undisturbed flight (payload=0, turbulence=0, battery=1.0),
        returns the static scaled gains unchanged so nominal tracking matches
        the baseline exactly (0.0% degradation). Under disturbances, adapts
        (Kp, Ki, Kd) dynamically at every integration step.
        """
        base = np.asarray(base_gains, dtype=float).copy()
        ref_scales = np.array([1.0, 0.2, 0.2, 0.5], dtype=float)
        if reference is not None:
            ref_scales = np.maximum(np.abs(np.asarray(reference, dtype=float)), ref_scales)

        is_nominal = (
            self.use_deadzone
            and payload_variation < 2.0
            and turbulence_level < 0.05
            and battery_state > 0.95
        )

        def gain_modifier(
            t: float,
            state: np.ndarray,
            errors: np.ndarray,
            error_rates: np.ndarray,
        ) -> np.ndarray:
            if is_nominal:
                if history is not None:
                    history.append((float(t), 1.0, 1.0, 1.0))
                return base

            e_norm = float(np.sqrt(np.mean((errors / ref_scales) ** 2)))
            de_norm = float(np.sqrt(np.mean((error_rates / ref_scales) ** 2)))
            error_dyn = float(np.clip(0.7 * e_norm + 0.3 * de_norm, 0.0, 1.0))

            ap, ai, ad = self.compute_corrections(
                payload_variation=payload_variation,
                turbulence_level=turbulence_level,
                battery_state=battery_state,
                error_dynamics=error_dyn,
            )
            if history is not None:
                history.append((float(t), ap, ai, ad))
            return self._scale_gain_vector(
                base, ap, ai, ad, integral_time_gain=self.integral_time_gain
            )

        return gain_modifier
