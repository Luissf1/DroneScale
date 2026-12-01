"""
Quadrotor Closed-Loop Simulator
===============================

Runs deterministic time-domain simulations of the 6-DOF quadrotor under
PID or real-time fuzzy-adaptive PID control.

Key architectural improvements over earlier versions:
    1. Pure 16-state augmented ODE [x(12), integral_errors(4)] with clamping
       anti-windup. Eliminates mutable ``nonlocal`` integral corruption inside
       adaptive Runge-Kutta steps.
    2. Supports both fast deterministic fixed-step RK4 (default, matching
       RK45 to < 1e-4) and adaptive ``scipy.integrate.solve_ivp('RK45')``.
    3. Multi-axis performance evaluation across ALL controlled axes
       [z, phi, theta, psi], plus dimensionless control-effort regularization
       so PSO has a unique, physically well-posed interior optimum.
    4. Vectorized ``simulate_batch()`` evaluates an entire PSO swarm across
       a scenario in a single NumPy loop (~50-100x faster than scalar loops)
       with identical numerical results to ``simulate(..., method='RK4')``.

Author: Luis Adrian Silva Reyes
"""

from dataclasses import dataclass, field
import inspect
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from src.dynamics.quadrotor_model import QuadrotorDynamics


# Characteristic reference scales used to normalize tracking errors across
# altitude [m] and attitude [rad] axes when a reference component is zero.
AXIS_NORM_SCALES = np.array([1.0, 0.1, 0.1, 0.5], dtype=float)


@dataclass
class SimulationResult:
    """Container for single-trajectory simulation outputs."""

    t: np.ndarray
    X: np.ndarray                    # shape (12, N)
    metrics: Dict[str, float] = field(default_factory=dict)
    fitness: float = float("inf")
    U: Optional[np.ndarray] = None   # shape (4, N) control history


class Simulator:
    """
    Time-domain closed-loop simulator for the quadrotor with PID / fuzzy control.

    Args:
        dynamics: QuadrotorDynamics instance.
        t_span: (t_start, t_end) simulation horizon in seconds.
        n_points: Number of output time samples.
        tol_settling: Fractional settling-band tolerance (default 2%).
        cost_weights: (w_ts, w_mp, w_itse, w_iae) primary tracking weights.
        effort_weight: Dimensionless control-effort regularization weight.
        method: Default ODE integrator ('RK4' or 'RK45').
    """

    def __init__(
        self,
        dynamics: QuadrotorDynamics,
        t_span: tuple = (0.0, 10.0),
        n_points: int = 500,
        tol_settling: float = 0.02,
        cost_weights: tuple = (0.3, 0.3, 0.2, 0.2),
        effort_weight: float = 0.05,
        method: str = "RK4",
    ):
        self.dynamics = dynamics
        self.t_span = t_span
        self.n_points = n_points
        self.tol_settling = tol_settling
        self.cost_weights = cost_weights
        self.effort_weight = effort_weight
        self.method = method.upper()
        if self.method not in ("RK4", "RK45"):
            raise ValueError(f"Unsupported method '{method}'. Use 'RK4' or 'RK45'.")

    # ------------------------------------------------------------------ #
    # Public API: single-trajectory simulation
    # ------------------------------------------------------------------ #
    def simulate(
        self,
        gains: np.ndarray,
        reference: np.ndarray,
        gain_modifier: Optional[Callable] = None,
        disturbance_fn: Optional[Callable[[float, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
        method: Optional[str] = None,
    ) -> SimulationResult:
        """
        Simulate the 16-state closed-loop quadrotor system.

        Args:
            gains: Base 12-element PID gain vector.
            reference: Desired [z, phi, theta, psi] vector [4].
            gain_modifier: Optional real-time gain adapter callable. Supports:
                - ``gain_modifier(t, state) -> gains``
                - ``gain_modifier(t, state, errors, error_rates) -> gains``
            disturbance_fn: Optional external wind disturbance callable
                ``(t, state) -> (forces_3, torques_3)``.
            method: Optional override for ODE solver ('RK4' or 'RK45').

        Returns:
            SimulationResult with trajectory, control history, metrics, and fitness.
        """
        solver = (method or self.method).upper()
        gains_arr = np.asarray(gains, dtype=float)
        ref_arr = np.asarray(reference, dtype=float)
        t_eval = np.linspace(self.t_span[0], self.t_span[1], self.n_points)

        # Detect whether gain_modifier expects 2 args or 4 args
        gm_arity = 0
        if gain_modifier is not None:
            try:
                gm_arity = len(inspect.signature(gain_modifier).parameters)
            except (TypeError, ValueError):
                gm_arity = 2

        def eval_control(t: float, y: np.ndarray):
            state = y[:12]
            int_err = y[12:16]

            _, _, z, phi, theta, psi, _, _, vz, p, q, r = state
            errors = np.array(
                [ref_arr[0] - z, ref_arr[1] - phi, ref_arr[2] - theta, ref_arr[3] - psi],
                dtype=float,
            )
            de = np.array([-vz, -p, -q, -r], dtype=float)

            if gain_modifier is None:
                cur_gains = gains_arr
            elif gm_arity >= 4:
                cur_gains = gain_modifier(t, state, errors, de)
            else:
                cur_gains = gain_modifier(t, state)

            Kp = np.array([cur_gains[0], cur_gains[3], cur_gains[6], cur_gains[9]], dtype=float)
            Ki = np.array([cur_gains[1], cur_gains[4], cur_gains[7], cur_gains[10]], dtype=float)
            Kd = np.array([cur_gains[2], cur_gains[5], cur_gains[8], cur_gains[11]], dtype=float)

            u_raw = Kp * errors + Ki * int_err + Kd * de
            u_raw[0] += self.dynamics.params.nominal_mass * self.dynamics.g

            u_low = np.array(
                [0.0, -self.dynamics.params.u2_max, -self.dynamics.params.u3_max, -self.dynamics.params.u4_max],
                dtype=float,
            )
            u_high = np.array(
                [self.dynamics.params.u1_max, self.dynamics.params.u2_max, self.dynamics.params.u3_max, self.dynamics.params.u4_max],
                dtype=float,
            )
            controls = np.clip(u_raw, u_low, u_high)
            d_int = self.dynamics.compute_integral_derivatives(errors, u_raw)
            return controls, d_int

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            state = y[:12]
            controls, d_int = eval_control(t, y)
            forces, torques = (
                disturbance_fn(t, state) if disturbance_fn is not None else (None, None)
            )
            dx = self.dynamics.derivatives(
                t, state, controls,
                disturbance_forces=forces,
                disturbance_torques=torques,
            )
            return np.concatenate([dx, d_int])

        y0 = np.zeros(16, dtype=float)

        if solver == "RK4":
            Y = np.zeros((16, self.n_points), dtype=float)
            U = np.zeros((4, self.n_points), dtype=float)
            y = y0.copy()
            dt = float(t_eval[1] - t_eval[0])
            diverged = False

            for idx in range(self.n_points):
                t_cur = float(t_eval[idx])
                Y[:, idx] = y
                u_cur, _ = eval_control(t_cur, y)
                U[:, idx] = u_cur

                if idx < self.n_points - 1:
                    k1 = rhs(t_cur, y)
                    k2 = rhs(t_cur + 0.5 * dt, y + 0.5 * dt * k1)
                    k3 = rhs(t_cur + 0.5 * dt, y + 0.5 * dt * k2)
                    k4 = rhs(t_cur + dt, y + dt * k3)
                    y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                    if not np.all(np.isfinite(y)) or np.max(np.abs(y[:12])) > 1e4:
                        diverged = True
                        break

            if diverged:
                return SimulationResult(
                    t=np.array([0.0]),
                    X=np.zeros((12, 1)),
                    metrics=self._default_metrics(),
                    fitness=1000.0,
                )

            X = Y[:12, :]
            t_out = t_eval
        else:
            sol = solve_ivp(
                rhs,
                self.t_span,
                y0,
                t_eval=t_eval,
                method="RK45",
                rtol=1e-5,
                atol=1e-7,
            )
            if not sol.success or not np.all(np.isfinite(sol.y)):
                return SimulationResult(
                    t=np.array([0.0]),
                    X=np.zeros((12, 1)),
                    metrics=self._default_metrics(),
                    fitness=1000.0,
                )
            X = sol.y[:12, :]
            t_out = sol.t
            U = np.zeros((4, len(t_out)), dtype=float)
            for idx in range(len(t_out)):
                U[:, idx], _ = eval_control(float(t_out[idx]), sol.y[:, idx])

        metrics = self._compute_metrics(t_out, X, ref_arr, U)
        fitness = self._compute_fitness(metrics)
        return SimulationResult(t=t_out, X=X, metrics=metrics, fitness=fitness, U=U)

    # ------------------------------------------------------------------ #
    # Public API: vectorized batch simulation (for high-speed PSO)
    # ------------------------------------------------------------------ #
    def simulate_batch(
        self,
        gains_batch: np.ndarray,
        reference: np.ndarray,
    ) -> np.ndarray:
        """
        Vectorized fixed-step RK4 simulation for a batch of B PID gain vectors.

        Mathematically identical to calling ``simulate(gains, reference, method='RK4')``
        for each row of ``gains_batch``, but ~50-100x faster via NumPy vectorization.

        Args:
            gains_batch: Array of shape (B, 12).
            reference: Desired [z, phi, theta, psi] vector of shape (4,).

        Returns:
            fitnesses: Array of shape (B,) containing scalar fitness values.
        """
        G = np.asarray(gains_batch, dtype=float)
        if G.ndim == 1:
            G = G[None, :]
        B = G.shape[0]
        ref = np.asarray(reference, dtype=float)

        t_eval = np.linspace(self.t_span[0], self.t_span[1], self.n_points)
        dt = float(t_eval[1] - t_eval[0])
        N = self.n_points

        # Extract gains per axis: shape (B, 4)
        Kp = G[:, [0, 3, 6, 9]]
        Ki = G[:, [1, 4, 7, 10]]
        Kd = G[:, [2, 5, 8, 11]]

        p = self.dynamics.params
        m = p.mass
        g = p.gravity
        l = p.arm_length
        Kf = p.friction
        Ixx, Iyy, Izz = p.Ixx, p.Iyy, p.Izz
        eta = p.thrust_efficiency
        u1_ff = p.nominal_mass * g

        u_low = np.array([0.0, -p.u2_max, -p.u3_max, -p.u4_max], dtype=float)
        u_high = np.array([p.u1_max, p.u2_max, p.u3_max, p.u4_max], dtype=float)
        u_scales = p.control_scales()

        # State arrays: y has shape (B, 16)
        y = np.zeros((B, 16), dtype=float)
        # Store controlled outputs [z, phi, theta, psi] and control effort
        traj = np.zeros((B, 4, N), dtype=float)
        effort_sq = np.zeros((B, N), dtype=float)
        diverged = np.zeros(B, dtype=bool)

        def rhs_batch(y_cur: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            phi = y_cur[:, 3]
            theta = y_cur[:, 4]
            psi = y_cur[:, 5]
            vx = y_cur[:, 6]
            vy = y_cur[:, 7]
            vz = y_cur[:, 8]
            pr = y_cur[:, 9]
            qr = y_cur[:, 10]
            rr = y_cur[:, 11]

            # Controlled outputs and rates: shape (B, 4)
            out = y_cur[:, 2:6]
            vel = y_cur[:, 8:12]
            err = ref[None, :] - out
            de = -vel
            int_err = y_cur[:, 12:16]

            u_raw = Kp * err + Ki * int_err + Kd * de
            u_raw[:, 0] += u1_ff
            u_sat = np.clip(u_raw, u_low[None, :], u_high[None, :])

            # Anti-windup gating
            block = ((u_raw >= u_high[None, :]) & (err > 0.0)) | (
                (u_raw <= u_low[None, :]) & (err < 0.0)
            )
            d_int = np.where(block, 0.0, err)

            U1 = u_sat[:, 0] * eta
            U2 = u_sat[:, 1] * eta
            U3 = u_sat[:, 2] * eta
            U4 = u_sat[:, 3] * eta

            cphi, sphi = np.cos(phi), np.sin(phi)
            ctheta, stheta = np.cos(theta), np.sin(theta)
            cpsi, spsi = np.cos(psi), np.sin(psi)

            Fx = (spsi * sphi + cpsi * stheta * cphi) * U1
            Fy = (-cpsi * sphi + spsi * stheta * cphi) * U1
            Fz = (ctheta * cphi) * U1

            dy = np.empty_like(y_cur)
            dy[:, 0] = vx
            dy[:, 1] = vy
            dy[:, 2] = vz
            dy[:, 3] = pr
            dy[:, 4] = qr
            dy[:, 5] = rr
            dy[:, 6] = Fx / m - Kf * vx
            dy[:, 7] = Fy / m - Kf * vy
            dy[:, 8] = Fz / m - g - Kf * vz
            dy[:, 9] = (l * U2 + qr * rr * (Iyy - Izz)) / Ixx
            dy[:, 10] = (l * U3 + pr * rr * (Izz - Ixx)) / Iyy
            dy[:, 11] = (U4 + pr * qr * (Ixx - Iyy)) / Izz
            dy[:, 12:16] = d_int
            return dy, u_sat

        for idx in range(N):
            traj[:, :, idx] = y[:, 2:6]
            k1, u_cur = rhs_batch(y)

            du = u_cur.copy()
            du[:, 0] -= u1_ff
            effort_sq[:, idx] = np.mean((du / u_scales[None, :]) ** 2, axis=1)

            if idx < N - 1:
                k2, _ = rhs_batch(y + 0.5 * dt * k1)
                k3, _ = rhs_batch(y + 0.5 * dt * k2)
                k4, _ = rhs_batch(y + dt * k3)
                y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                bad = (~np.all(np.isfinite(y_next), axis=1)) | (
                    np.max(np.abs(y_next[:, :12]), axis=1) > 1e4
                )
                diverged |= bad
                # Keep diverged trajectories zeroed so they don't generate NaN warnings
                y_next[diverged] = 0.0
                y = y_next

        # Compute exact multi-axis metrics for each trajectory in the batch
        fitnesses = np.empty(B, dtype=float)
        for b in range(B):
            if diverged[b]:
                fitnesses[b] = 1000.0
            else:
                metrics = self._compute_metrics_from_outputs(
                    t_eval, traj[b], ref, effort_sq[b]
                )
                fitnesses[b] = self._compute_fitness(metrics)

        return fitnesses

    # ------------------------------------------------------------------ #
    # Multi-axis metrics & fitness
    # ------------------------------------------------------------------ #
    def _compute_metrics(
        self,
        t: np.ndarray,
        X: np.ndarray,
        reference: np.ndarray,
        U: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        outputs = X[2:6, :]  # [z, phi, theta, psi]
        if U is not None:
            du = U.copy()
            du[0, :] -= self.dynamics.params.nominal_mass * self.dynamics.g
            u_scales = self.dynamics.params.control_scales()
            effort_sq = np.mean((du / u_scales[:, None]) ** 2, axis=0)
        else:
            effort_sq = np.zeros_like(t)
        return self._compute_metrics_from_outputs(t, outputs, reference, effort_sq)

    def _compute_metrics_from_outputs(
        self,
        t: np.ndarray,
        outputs: np.ndarray,
        reference: np.ndarray,
        effort_sq: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute normalized tracking metrics across all active axes
        [z, phi, theta, psi] plus altitude-specific diagnostics.

        An axis k is 'active' if either its reference is nonzero OR it
        experiences nonzero excursion (e.g., under wind gust torques).
        """
        T = max(float(t[-1] - t[0]), 1e-6)
        errors = reference[:, None] - outputs  # shape (4, N)

        # Determine active axes (altitude is always active)
        active_axes = [0]
        for k in range(1, 4):
            if abs(reference[k]) > 1e-6 or float(np.max(np.abs(errors[k]))) > 1e-4:
                active_axes.append(k)

        iae_list = []
        itse_list = []
        ts_list = []
        mp_list = []
        rmse_list = []

        for k in active_axes:
            r_k = float(reference[k])
            scale_k = max(abs(r_k), float(AXIS_NORM_SCALES[k]))
            e_norm = errors[k] / scale_k

            rmse_list.append(float(np.sqrt(np.mean(e_norm ** 2))))
            iae_list.append(float(np.trapezoid(np.abs(e_norm), t)))
            itse_list.append(float(np.trapezoid(t * (e_norm ** 2), t)))

            # Settling time (2% band of normalized step)
            inside = np.abs(e_norm) <= self.tol_settling
            t_set = float(t[-1])
            for i in range(len(t) - 1, -1, -1):
                if inside[i]:
                    t_set = float(t[i])
                else:
                    break
            ts_list.append(t_set)

            # Overshoot (%) in the direction of the step (or peak excursion if r_k == 0)
            if abs(r_k) > 1e-6:
                signed_out = outputs[k] * np.sign(r_k)
                peak = float(np.max(signed_out))
                mp = max(0.0, (peak - abs(r_k)) / abs(r_k) * 100.0)
            else:
                mp = float(np.max(np.abs(e_norm))) * 100.0
            mp_list.append(mp)

        # Mean normalized control effort over [0, T]
        ctrl_effort = float(np.trapezoid(effort_sq, t) / T)

        return {
            "RMSE": float(np.mean(rmse_list)),
            "IAE": float(np.mean(iae_list)),
            "ITSE": float(np.mean(itse_list)),
            "t_settling": float(np.mean(ts_list)),
            "overshoot": float(np.mean(mp_list)),
            "control_effort": ctrl_effort,
            "z_t_settling": float(ts_list[0]),
            "z_overshoot": float(mp_list[0]),
            "z_IAE": float(iae_list[0]),
            "n_active_axes": int(len(active_axes)),
        }

    def _compute_fitness(self, metrics: Dict[str, float]) -> float:
        """
        Compute composite scalar fitness J (lower is better).

        Combines normalized settling time, overshoot, ITSE, IAE, and
        dimensionless control-effort regularization.
        """
        w_ts, w_mp, w_itse, w_iae = self.cost_weights
        T_horizon = max(float(self.t_span[1] - self.t_span[0]), 1e-6)

        t_norm = min(metrics["t_settling"] / T_horizon, 1.0)
        mp_norm = min(metrics["overshoot"] / 100.0, 1.0)
        itse_norm = min(metrics["ITSE"] / 50.0, 1.0)
        iae_norm = min(metrics["IAE"] / 20.0, 1.0)
        effort_norm = min(metrics.get("control_effort", 0.0), 1.0)

        return float(
            w_ts * t_norm
            + w_mp * mp_norm
            + w_itse * itse_norm
            + w_iae * iae_norm
            + self.effort_weight * effort_norm
        )

    @staticmethod
    def _default_metrics() -> Dict[str, float]:
        return {
            "RMSE": 10.0,
            "IAE": 50.0,
            "ITSE": 100.0,
            "t_settling": 10.0,
            "overshoot": 100.0,
            "control_effort": 1.0,
            "z_t_settling": 10.0,
            "z_overshoot": 100.0,
            "z_IAE": 50.0,
            "n_active_axes": 1,
        }
