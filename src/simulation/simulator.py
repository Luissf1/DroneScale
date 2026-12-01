"""
Quadrotor Closed-Loop Simulator
===============================

Runs deterministic time-domain simulations of the 6-DOF quadrotor under
PID or real-time fuzzy-adaptive PID control.

Key architectural features:
    1. Pure 16-state augmented ODE [x(12), integral_errors(4)] with clamping
       anti-windup. Eliminates mutable ``nonlocal`` integral corruption inside
       adaptive Runge-Kutta steps.
    2. Supports both fast deterministic fixed-step RK4 (default, matching
       RK45 to < 1e-3) and adaptive ``scipy.integrate.solve_ivp('RK45')``.
    3. Multi-axis performance evaluation across ALL controlled axes
       [z, phi, theta, psi], plus dimensionless LQR control-effort energy
       regularization so PSO has a unique, strictly interior optimum.
    4. High-speed vectorized ``simulate_batch()`` and ``simulate_batch_multi()``
       (combining all particles and scenarios in one NumPy RK4 loop with fully
       vectorized metrics) delivering >100x speedup for multi-run PSO while
       matching ``simulate(..., method='RK4')`` to machine precision.

Author: Luis Adrian Silva Reyes
"""

from dataclasses import dataclass, field
import inspect
from typing import Callable, Dict, List, Optional, Tuple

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
        effort_weight: Dimensionless LQR control-effort regularization weight.
        method: Default ODE integrator ('RK4' or 'RK45').
    """

    def __init__(
        self,
        dynamics: QuadrotorDynamics,
        t_span: tuple = (0.0, 10.0),
        n_points: int = 500,
        tol_settling: float = 0.02,
        cost_weights: tuple = (0.3, 0.3, 0.2, 0.2),
        effort_weight: float = 0.15,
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

        gm_arity = 0
        if gain_modifier is not None:
            try:
                gm_arity = len(inspect.signature(gain_modifier).parameters)
            except (TypeError, ValueError):
                gm_arity = 2

        p = self.dynamics.params
        u_low = np.array([0.0, -p.u2_max, -p.u3_max, -p.u4_max], dtype=float)
        u_high = np.array([p.u1_max, p.u2_max, p.u3_max, p.u4_max], dtype=float)
        u1_ff = p.nominal_mass * self.dynamics.g

        def eval_control(t: float, y: np.ndarray):
            state = y[:12]
            int_err = y[12:16]

            _, _, z, phi, theta, psi, _, _, vz, pr, qr, rr = state
            errors = np.array(
                [ref_arr[0] - z, ref_arr[1] - phi, ref_arr[2] - theta, ref_arr[3] - psi],
                dtype=float,
            )
            de = np.array([-vz, -pr, -qr, -rr], dtype=float)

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
            u_raw[0] += u1_ff
            controls = np.clip(u_raw, u_low, u_high)
            d_int = self.dynamics.compute_integral_derivatives(errors, u_raw)
            return controls, u_raw, d_int

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            state = y[:12]
            controls, _, d_int = eval_control(t, y)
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
            U_raw_hist = np.zeros((4, self.n_points), dtype=float)
            y = y0.copy()
            dt = float(t_eval[1] - t_eval[0])
            diverged = False

            for idx in range(self.n_points):
                t_cur = float(t_eval[idx])
                Y[:, idx] = y
                u_cur, u_raw_cur, _ = eval_control(t_cur, y)
                U[:, idx] = u_cur
                U_raw_hist[:, idx] = u_raw_cur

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
            U_raw_hist = np.zeros((4, len(t_out)), dtype=float)
            for idx in range(len(t_out)):
                U[:, idx], U_raw_hist[:, idx], _ = eval_control(
                    float(t_out[idx]), sol.y[:, idx]
                )

        metrics = self._compute_metrics(t_out, X, ref_arr, U, U_raw_hist)
        fitness = self._compute_fitness(metrics)
        return SimulationResult(t=t_out, X=X, metrics=metrics, fitness=fitness, U=U)

    # ------------------------------------------------------------------ #
    # Public API: high-speed vectorized batch simulation (for PSO)
    # ------------------------------------------------------------------ #
    def simulate_batch(
        self,
        gains_batch: np.ndarray,
        reference: np.ndarray,
        disturbance_fn: Optional[Callable[[float, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> np.ndarray:
        """Vectorized fixed-step RK4 simulation for B gain vectors on 1 scenario."""
        refs = np.asarray(reference, dtype=float)[None, :]
        return self.simulate_batch_multi(gains_batch, refs, disturbance_fn=disturbance_fn)

    def simulate_batch_multi(
        self,
        gains_batch: np.ndarray,
        references: np.ndarray,
        disturbance_fn: Optional[Callable[[float, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> np.ndarray:
        """
        Vectorized fixed-step RK4 simulation for B gain vectors evaluated across
        S scenarios simultaneously in a single (B*S, 12) NumPy loop.

        Integrates the exact coupled 12-state controlled subsystem
        ``[z, phi, theta, psi, vz, p, q, r, I_z, I_phi, I_theta, I_psi]``
        (horizontal x, y, vx, vy do not feed back into altitude or attitude),
        producing mathematically identical fitness values to ``simulate(..., method='RK4')``.

        Args:
            gains_batch: Array of shape (B, 12).
            references: Array of shape (S, 4) of scenario references.

        Returns:
            mean_fitness: Array of shape (B,) with mean fitness across the S scenarios.
        """
        G = np.asarray(gains_batch, dtype=float)
        if G.ndim == 1:
            G = G[None, :]
        R = np.asarray(references, dtype=float)
        if R.ndim == 1:
            R = R[None, :]

        B = G.shape[0]
        S = R.shape[0]
        M = B * S

        N = self.n_points
        t_eval = np.linspace(self.t_span[0], self.t_span[1], N)
        dt = float(t_eval[1] - t_eval[0])

        # Expand gains (B, 12) and references (S, 4) into (M, ...)
        G_all = np.repeat(G, S, axis=0)
        R_all = np.tile(R, (B, 1))

        Kp = G_all[:, [0, 3, 6, 9]]
        Ki = G_all[:, [1, 4, 7, 10]]
        Kd = G_all[:, [2, 5, 8, 11]]

        p = self.dynamics.params
        inv_m = 1.0 / p.mass
        g = p.gravity
        l = p.arm_length
        Kf = p.friction
        inv_Ixx = 1.0 / p.Ixx
        inv_Iyy = 1.0 / p.Iyy
        inv_Izz = 1.0 / p.Izz
        dI_yz = p.Iyy - p.Izz
        dI_zx = p.Izz - p.Ixx
        dI_xy = p.Ixx - p.Iyy
        eta = p.thrust_efficiency
        u1_ff = p.nominal_mass * g

        u_low = np.array([0.0, -p.u2_max, -p.u3_max, -p.u4_max], dtype=float)
        u_high = np.array([p.u1_max, p.u2_max, p.u3_max, p.u4_max], dtype=float)
        inv_u_scales = 1.0 / p.control_scales()

        # Coupled reduced state: [z, phi, theta, psi, vz, p, q, r, Iz, Iphi, Itheta, Ipsi]
        y = np.zeros((M, 12), dtype=float)
        traj = np.empty((M, 4, N), dtype=float)
        effort_sq = np.empty((M, N), dtype=float)
        diverged = np.zeros(M, dtype=bool)

        # Precompute time-dependent wind disturbance (forces_z, tau_phi, tau_theta, tau_psi)
        # at RK4 stage times (t, t + 0.5*dt, t + dt) when disturbance_fn is provided.
        if disturbance_fn is not None:
            zero_s = np.zeros(12, dtype=float)
            w_f0 = np.empty((N, 3), dtype=float)
            w_t0 = np.empty((N, 3), dtype=float)
            w_fm = np.empty((N, 3), dtype=float)
            w_tm = np.empty((N, 3), dtype=float)
            w_f1 = np.empty((N, 3), dtype=float)
            w_t1 = np.empty((N, 3), dtype=float)
            for i in range(N):
                ti = float(t_eval[i])
                w_f0[i], w_t0[i] = disturbance_fn(ti, zero_s)
                w_fm[i], w_tm[i] = disturbance_fn(ti + 0.5 * dt, zero_s)
                w_f1[i], w_t1[i] = disturbance_fn(ti + dt, zero_s)
        else:
            w_f0 = w_t0 = w_fm = w_tm = w_f1 = w_t1 = None

        def rhs_coupled(
            yc: np.ndarray,
            fw: Optional[np.ndarray] = None,
            tw: Optional[np.ndarray] = None,
        ) -> Tuple[np.ndarray, np.ndarray]:
            phi = yc[:, 1]
            theta = yc[:, 2]
            vz = yc[:, 4]
            pr = yc[:, 5]
            qr = yc[:, 6]
            rr = yc[:, 7]

            err = R_all - yc[:, 0:4]
            u_raw = Kp * err + Ki * yc[:, 8:12] - Kd * yc[:, 4:8]
            u_raw[:, 0] += u1_ff
            u_sat = np.clip(u_raw, u_low, u_high)

            block = ((u_raw >= u_high) & (err > 0.0)) | ((u_raw <= u_low) & (err < 0.0))
            d_int = np.where(block, 0.0, err)

            U1 = u_sat[:, 0] * eta
            U2 = u_sat[:, 1] * eta
            U3 = u_sat[:, 2] * eta
            U4 = u_sat[:, 3] * eta

            fz = (np.cos(theta) * np.cos(phi)) * U1
            tau_phi = l * U2
            tau_theta = l * U3
            tau_psi = U4
            if fw is not None:
                fz = fz + fw[2]
            if tw is not None:
                tau_phi = tau_phi + tw[0]
                tau_theta = tau_theta + tw[1]
                tau_psi = tau_psi + tw[2]

            dy = np.empty_like(yc)
            dy[:, 0:4] = yc[:, 4:8]
            dy[:, 4] = fz * inv_m - g - Kf * vz
            dy[:, 5] = (tau_phi + qr * rr * dI_yz) * inv_Ixx
            dy[:, 6] = (tau_theta + pr * rr * dI_zx) * inv_Iyy
            dy[:, 7] = (tau_psi + pr * qr * dI_xy) * inv_Izz
            dy[:, 8:12] = d_int
            return dy, u_raw

        for idx in range(N):
            traj[:, :, idx] = y[:, 0:4]
            if w_f0 is not None:
                k1, u_raw_cur = rhs_coupled(y, w_f0[idx], w_t0[idx])
            else:
                k1, u_raw_cur = rhs_coupled(y)

            du = u_raw_cur.copy()
            du[:, 0] -= u1_ff
            # Sum of squared normalized control efforts across all 4 axes (LQR energy)
            effort_sq[:, idx] = np.sum((du * inv_u_scales) ** 2, axis=1)

            if idx < N - 1:
                if w_f0 is not None:
                    k2, _ = rhs_coupled(y + 0.5 * dt * k1, w_fm[idx], w_tm[idx])
                    k3, _ = rhs_coupled(y + 0.5 * dt * k2, w_fm[idx], w_tm[idx])
                    k4, _ = rhs_coupled(y + dt * k3, w_f1[idx], w_t1[idx])
                else:
                    k2, _ = rhs_coupled(y + 0.5 * dt * k1)
                    k3, _ = rhs_coupled(y + 0.5 * dt * k2)
                    k4, _ = rhs_coupled(y + dt * k3)
                y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                bad = (~np.all(np.isfinite(y_next), axis=1)) | (
                    np.max(np.abs(y_next[:, :8]), axis=1) > 1e4
                )
                if np.any(bad):
                    diverged |= bad
                    y_next[diverged] = 0.0
                y = y_next

        # ------------------------------------------------------------------ #
        # Fully vectorized multi-axis metrics across all M = B*S trajectories
        # ------------------------------------------------------------------ #
        # errors shape: (M, 4, N)
        errors = R_all[:, :, None] - traj
        abs_ref = np.abs(R_all)  # (M, 4)
        scales = np.maximum(abs_ref, AXIS_NORM_SCALES[None, :])  # (M, 4)
        e_norm = errors / scales[:, :, None]
        abs_e = np.abs(e_norm)

        # Active axis mask: altitude always active; attitude active if |ref|>1e-6 or max|err|>1e-4
        active = np.zeros((M, 4), dtype=bool)
        active[:, 0] = True
        active[:, 1:4] = (abs_ref[:, 1:4] > 1e-6) | (
            np.max(np.abs(errors[:, 1:4, :]), axis=2) > 1e-4
        )
        n_active = np.sum(active, axis=1).astype(float)  # (M,)

        # Trapezoidal integration along axis=2 (time)
        iae_axis = np.trapezoid(abs_e, t_eval, axis=2)                      # (M, 4)
        itse_axis = np.trapezoid(t_eval[None, None, :] * (e_norm ** 2), t_eval, axis=2)

        # Vectorized settling time: find LAST index where |e_norm| > tol_settling
        outside = abs_e > self.tol_settling                                 # (M, 4, N)
        # Flip along time axis to locate last True quickly
        any_out = np.any(outside, axis=2)                                   # (M, 4)
        last_out_from_end = np.argmax(outside[:, :, ::-1], axis=2)          # (M, 4)
        last_out_idx = (N - 1) - last_out_from_end                          # (M, 4)
        # First settled sample is last_out_idx + 1 (or t[-1] if outside at final step)
        settle_idx = np.where(any_out, np.minimum(last_out_idx + 1, N - 1), 0)
        ts_axis = np.where(outside[:, :, -1], t_eval[-1], t_eval[settle_idx])

        # Vectorized overshoot (%)
        nonzero_ref = abs_ref > 1e-6
        signed_out = traj * np.sign(R_all)[:, :, None]
        peak_out = np.max(signed_out, axis=2)
        mp_step = np.maximum(0.0, (peak_out - abs_ref) / np.maximum(abs_ref, 1e-12) * 100.0)
        mp_zero = np.max(abs_e, axis=2) * 100.0
        mp_axis = np.where(nonzero_ref, mp_step, mp_zero)

        # Average each metric over active axes
        iae = np.sum(iae_axis * active, axis=1) / n_active
        itse = np.sum(itse_axis * active, axis=1) / n_active
        ts = np.sum(ts_axis * active, axis=1) / n_active
        mp = np.sum(mp_axis * active, axis=1) / n_active

        # LQR control-effort energy integral over [0, T]
        ctrl_energy = np.trapezoid(effort_sq, t_eval, axis=1)

        w_ts, w_mp, w_itse, w_iae = self.cost_weights
        T_horizon = max(float(self.t_span[1] - self.t_span[0]), 1e-6)
        fit_all = (
            w_ts * np.minimum(ts / T_horizon, 1.0)
            + w_mp * np.minimum(mp / 100.0, 1.0)
            + w_itse * np.minimum(itse / 50.0, 1.0)
            + w_iae * np.minimum(iae / 20.0, 1.0)
            + self.effort_weight * np.minimum(ctrl_energy / 4.0, 1.0)
        )
        fit_all[diverged] = 1000.0

        # Reshape (B*S,) -> (B, S) and average across scenarios
        return np.mean(fit_all.reshape(B, S), axis=1)

    # ------------------------------------------------------------------ #
    # Multi-axis metrics & fitness (single trajectory)
    # ------------------------------------------------------------------ #
    def _compute_metrics(
        self,
        t: np.ndarray,
        X: np.ndarray,
        reference: np.ndarray,
        U: Optional[np.ndarray] = None,
        U_raw: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        outputs = X[2:6, :]  # [z, phi, theta, psi]
        u_for_effort = U_raw if U_raw is not None else U
        if u_for_effort is not None:
            du = u_for_effort.copy()
            du[0, :] -= self.dynamics.params.nominal_mass * self.dynamics.g
            u_scales = self.dynamics.params.control_scales()
            effort_sq = np.sum((du / u_scales[:, None]) ** 2, axis=0)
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
        """Compute normalized tracking metrics across all active axes [z, phi, theta, psi]."""
        errors = reference[:, None] - outputs  # shape (4, N)

        active_axes = [0]
        for k in range(1, 4):
            if abs(reference[k]) > 1e-6 or float(np.max(np.abs(errors[k]))) > 1e-4:
                active_axes.append(k)

        iae_list, itse_list, ts_list, mp_list, rmse_list = [], [], [], [], []

        for k in active_axes:
            r_k = float(reference[k])
            scale_k = max(abs(r_k), float(AXIS_NORM_SCALES[k]))
            e_norm = errors[k] / scale_k

            rmse_list.append(float(np.sqrt(np.mean(e_norm ** 2))))
            iae_list.append(float(np.trapezoid(np.abs(e_norm), t)))
            itse_list.append(float(np.trapezoid(t * (e_norm ** 2), t)))

            outside = np.abs(e_norm) > self.tol_settling
            if outside[-1]:
                t_set = float(t[-1])
            elif not np.any(outside):
                t_set = float(t[0])
            else:
                last_out = int(len(t) - 1 - np.argmax(outside[::-1]))
                t_set = float(t[min(last_out + 1, len(t) - 1)])
            ts_list.append(t_set)

            if abs(r_k) > 1e-6:
                signed_out = outputs[k] * np.sign(r_k)
                peak = float(np.max(signed_out))
                mp = max(0.0, (peak - abs(r_k)) / abs(r_k) * 100.0)
            else:
                mp = float(np.max(np.abs(e_norm))) * 100.0
            mp_list.append(mp)

        ctrl_energy = float(np.trapezoid(effort_sq, t))

        return {
            "RMSE": float(np.mean(rmse_list)),
            "IAE": float(np.mean(iae_list)),
            "ITSE": float(np.mean(itse_list)),
            "t_settling": float(np.mean(ts_list)),
            "overshoot": float(np.mean(mp_list)),
            "control_effort": ctrl_energy,
            "z_t_settling": float(ts_list[0]),
            "z_overshoot": float(mp_list[0]),
            "z_IAE": float(iae_list[0]),
            "n_active_axes": int(len(active_axes)),
        }

    def _compute_fitness(self, metrics: Dict[str, float]) -> float:
        """
        Compute composite scalar fitness J (lower is better).

        Combines normalized settling time, overshoot, ITSE, IAE, and
        dimensionless LQR control-effort energy (normalized by 4.0 s).
        """
        w_ts, w_mp, w_itse, w_iae = self.cost_weights
        T_horizon = max(float(self.t_span[1] - self.t_span[0]), 1e-6)

        t_norm = min(metrics["t_settling"] / T_horizon, 1.0)
        mp_norm = min(metrics["overshoot"] / 100.0, 1.0)
        itse_norm = min(metrics["ITSE"] / 50.0, 1.0)
        iae_norm = min(metrics["IAE"] / 20.0, 1.0)
        effort_norm = min(metrics.get("control_effort", 0.0) / 4.0, 1.0)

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
            "control_effort": 4.0,
            "z_t_settling": 10.0,
            "z_overshoot": 100.0,
            "z_IAE": 50.0,
            "n_active_axes": 1,
        }
