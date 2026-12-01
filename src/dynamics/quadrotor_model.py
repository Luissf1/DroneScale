"""
Quadrotor Dynamics Model
========================

Implements the 6-DOF rigid-body dynamics of a quadrotor UAV using the
Newton-Euler formalism, parameterized for geometric-similarity scaling
studies and disturbance-rejection experiments.

State vector (12 elements):
    [x, y, z, phi, theta, psi, vx, vy, vz, p, q, r]

Control input vector (4 elements):
    U1: Collective thrust force [N]
    U2: Roll differential thrust force [N]   (torque = l * U2 [N·m])
    U3: Pitch differential thrust force [N]  (torque = l * U3 [N·m])
    U4: Yaw reaction torque [N·m]

Key physical modeling guarantees:
    1. Nominal gravity feedforward (m_nom * g) separates hover trim from
       PID error regulation, while unmodeled payload mass (mass > nominal_mass)
       creates a realistic steady-state disturbance.
    2. Actuator saturation limits scale physically with the airframe's nominal
       size (nominal_mass and arm_length), rather than staying fixed at 1.0x
       constants or magically increasing when payload is added.
    3. Battery voltage sag is modeled via ``thrust_efficiency`` (eta <= 1.0),
       reducing delivered actuator thrust/torque proportionally to V^2.
    4. External 3-D wind forces and aerodynamic gust torques enter the
       Newton-Euler equations directly.

Author: Luis Adrian Silva Reyes
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class QuadrotorParameters:
    """
    Physical parameters of a quadrotor airframe.

    Attributes:
        mass: Current total flight mass including any payload (kg).
        arm_length: Rotor-to-center-of-mass lever arm l (m).
        Ixx: Roll moment of inertia (kg·m²).
        Iyy: Pitch moment of inertia (kg·m²).
        Izz: Yaw moment of inertia (kg·m²).
        gravity: Gravitational acceleration g (m/s²).
        thrust_coeff: Rotor aerodynamic thrust coefficient b (N·s²).
        drag_coeff: Rotor aerodynamic drag coefficient d (N·m·s²).
        friction: Specific linear aerodynamic damping rate (1/s), entering
            translational acceleration as ``-friction * v``.
        nominal_mass: Unloaded airframe mass used to size motor actuator
            limits and hover feedforward (kg). Defaults to ``mass``.
        thrust_efficiency: Effective propulsion efficiency in (0, 1], used to
            model LiPo battery voltage sag (thrust proportional to V²).
    """

    mass: float = 1.0
    arm_length: float = 0.25
    Ixx: float = 0.1
    Iyy: float = 0.1
    Izz: float = 0.2
    gravity: float = 9.81
    thrust_coeff: float = 3.13e-5
    drag_coeff: float = 7.5e-7
    friction: float = 0.1
    nominal_mass: Optional[float] = None
    thrust_efficiency: float = 1.0

    def __post_init__(self) -> None:
        if self.nominal_mass is None:
            self.nominal_mass = self.mass
        if self.mass <= 0 or self.nominal_mass <= 0 or self.arm_length <= 0:
            raise ValueError("Mass, nominal_mass, and arm_length must be positive.")
        if self.Ixx <= 0 or self.Iyy <= 0 or self.Izz <= 0:
            raise ValueError("Moments of inertia must be positive.")
        if not (0.0 < self.thrust_efficiency <= 1.5):
            raise ValueError("thrust_efficiency must be in (0, 1.5].")

    # ------------------------------------------------------------------ #
    # Physically scaled actuator authority limits (based on nominal frame)
    # ------------------------------------------------------------------ #
    @property
    def u1_max(self) -> float:
        """Maximum collective thrust [N] (2:1 nominal thrust-to-weight ratio)."""
        return 2.0 * self.nominal_mass * self.gravity

    @property
    def u2_max(self) -> float:
        """Maximum roll differential force [N] (0.3 * m_nom * g; ~2.94 N at 1x)."""
        return 0.3 * self.nominal_mass * self.gravity

    @property
    def u3_max(self) -> float:
        """Maximum pitch differential force [N] (0.3 * m_nom * g; ~2.94 N at 1x)."""
        return 0.3 * self.nominal_mass * self.gravity

    @property
    def u4_max(self) -> float:
        """Maximum yaw reaction torque [N·m] (0.4 * l * m_nom * g; ~0.98 N·m at 1x)."""
        return 0.4 * self.arm_length * self.nominal_mass * self.gravity

    def control_scales(self) -> np.ndarray:
        """
        Return characteristic inertia-normalized control scales [U1, U2, U3, U4]
        for dimensionless LQR control-effort regularization.

        Chosen so that at the 1.0x nominal baseline (m=1, l=0.25, Ixx=0.1, Izz=0.2)
        the scales match [m*g, ~2.94 N, ~2.94 N, 1.0 N*m] = [9.81, 2.94, 2.94, 1.0],
        while scaling consistently with plant inertia-to-lever-arm ratios:
            U1_scale ~ m_nom * g       (lambda^1)
            U2,U3    ~ (Ixx / l) * a0  (lambda^(4/3))
            U4       ~ Izz * r0        (lambda^(5/3))
        """
        alpha_ref = 2.5    # rad/s^2 -> (0.1/0.25)*2.5 = 1.00 N at 1.0x (matches 0.1-0.2 rad steps)
        yaw_ref = 5.0      # rad/s^2 -> 0.2*5.0 = 1.00 N*m at 1.0x
        return np.array(
            [
                self.nominal_mass * self.gravity,
                (self.Ixx / self.arm_length) * alpha_ref,
                (self.Iyy / self.arm_length) * alpha_ref,
                self.Izz * yaw_ref,
            ],
            dtype=float,
        )


class QuadrotorDynamics:
    """
    6-DOF quadrotor rigid-body dynamics model with PID control interface.

    Attributes:
        params: QuadrotorParameters instance.
        g: Gravitational acceleration (m/s²).
    """

    def __init__(self, params: QuadrotorParameters):
        self.params = params
        self.g = params.gravity

    # ------------------------------------------------------------------ #
    # Control effort computation
    # ------------------------------------------------------------------ #
    def compute_control_effort(
        self,
        state: np.ndarray,
        gains: np.ndarray,
        reference: np.ndarray,
        integral_errors: Optional[np.ndarray] = None,
        dt: float = 0.0,
        use_feedforward: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute saturated PID control efforts for altitude and attitude.

        Args:
            state: Current 12-element state vector.
            gains: 12-element PID gain vector
                [Kp_z, Ki_z, Kd_z, Kp_phi, Ki_phi, Kd_phi,
                 Kp_theta, Ki_theta, Kd_theta, Kp_psi, Ki_psi, Kd_psi].
            reference: Desired [z, phi, theta, psi] vector [4].
            integral_errors: Accumulated integral errors [4] (optional).
            dt: Optional discrete time step for standalone calls. Inside the
                augmented ODE simulator, integration is handled cleanly as
                ODE states so ``dt=0.0`` is passed.
            use_feedforward: If True (default), adds nominal hover gravity
                feedforward ``m_nom * g`` to U1.

        Returns:
            controls: Saturated [U1, U2, U3, U4].
            errors: Tracking errors [e_z, e_phi, e_theta, e_psi].
            integral_errors: Updated integral error accumulator [4].
        """
        _, _, z, phi, theta, psi, _, _, vz, p, q, r = state
        z_des, phi_des, theta_des, psi_des = reference

        # Tracking errors and error derivatives (for step/constant references)
        errors = np.array(
            [z_des - z, phi_des - phi, theta_des - theta, psi_des - psi],
            dtype=float,
        )
        de = np.array([-vz, -p, -q, -r], dtype=float)

        if integral_errors is None:
            integral_errors = np.zeros(4, dtype=float)
        else:
            integral_errors = np.asarray(integral_errors, dtype=float).copy()

        if dt > 0.0:
            integral_errors = integral_errors + errors * dt

        # Extract per-axis gains
        Kp = np.array([gains[0], gains[3], gains[6], gains[9]], dtype=float)
        Ki = np.array([gains[1], gains[4], gains[7], gains[10]], dtype=float)
        Kd = np.array([gains[2], gains[5], gains[8], gains[11]], dtype=float)

        # Unsaturated PID command + optional nominal hover feedforward on U1
        U_raw = Kp * errors + Ki * integral_errors + Kd * de
        if use_feedforward:
            U_raw[0] += self.params.nominal_mass * self.g

        # Physically scaled actuator saturation limits
        u_low = np.array(
            [0.0, -self.params.u2_max, -self.params.u3_max, -self.params.u4_max],
            dtype=float,
        )
        u_high = np.array(
            [self.params.u1_max, self.params.u2_max, self.params.u3_max, self.params.u4_max],
            dtype=float,
        )
        controls = np.clip(U_raw, u_low, u_high)

        # Conditional-integration anti-windup for discrete standalone calls
        if dt > 0.0:
            saturated_hi = (U_raw > u_high) & (errors > 0.0)
            saturated_lo = (U_raw < u_low) & (errors < 0.0)
            windup_mask = saturated_hi | saturated_lo
            integral_errors[windup_mask] -= errors[windup_mask] * dt

        return controls, errors, integral_errors

    def compute_integral_derivatives(
        self,
        errors: np.ndarray,
        u_raw: np.ndarray,
    ) -> np.ndarray:
        """
        Compute anti-windup-gated integral error derivatives d(I_e)/dt.

        Integration halts on any axis that is saturated in the same direction
        as the tracking error (clamping anti-windup).
        """
        u_low = np.array(
            [0.0, -self.params.u2_max, -self.params.u3_max, -self.params.u4_max],
            dtype=float,
        )
        u_high = np.array(
            [self.params.u1_max, self.params.u2_max, self.params.u3_max, self.params.u4_max],
            dtype=float,
        )
        block = ((u_raw >= u_high) & (errors > 0.0)) | ((u_raw <= u_low) & (errors < 0.0))
        return np.where(block, 0.0, errors)

    # ------------------------------------------------------------------ #
    # ODE derivatives
    # ------------------------------------------------------------------ #
    def derivatives(
        self,
        t: float,
        state: np.ndarray,
        controls: np.ndarray,
        disturbance_forces: Optional[np.ndarray] = None,
        disturbance_torques: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute 12-element rigid-body state derivatives for ODE integration.

        Args:
            t: Current simulation time (s).
            state: Current 12-element state vector.
            controls: Commanded actuator inputs [U1, U2, U3, U4].
            disturbance_forces: Optional external wind forces [Fx, Fy, Fz] (N).
            disturbance_torques: Optional external disturbance torques
                [tau_phi, tau_theta, tau_psi] (N·m).

        Returns:
            dstate: 12-element state time-derivative vector.
        """
        _, _, _, phi, theta, psi, vx, vy, vz, p, q, r = state

        # Apply propulsion efficiency (models battery voltage sag on delivered thrust/torque)
        eta = self.params.thrust_efficiency
        U1 = controls[0] * eta
        U2 = controls[1] * eta
        U3 = controls[2] * eta
        U4 = controls[3] * eta

        m = self.params.mass
        g = self.g
        l = self.params.arm_length
        Kf = self.params.friction
        Ixx, Iyy, Izz = self.params.Ixx, self.params.Iyy, self.params.Izz

        # Body-to-inertial thrust projection (ZYX Euler angles)
        cphi, sphi = np.cos(phi), np.sin(phi)
        ctheta, stheta = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)

        Fx = (spsi * sphi + cpsi * stheta * cphi) * U1
        Fy = (-cpsi * sphi + spsi * stheta * cphi) * U1
        Fz = (ctheta * cphi) * U1

        if disturbance_forces is not None:
            Fx += disturbance_forces[0]
            Fy += disturbance_forces[1]
            Fz += disturbance_forces[2]

        # Linear accelerations (Kf is specific aerodynamic damping rate [1/s])
        ax = Fx / m - Kf * vx
        ay = Fy / m - Kf * vy
        az = Fz / m - g - Kf * vz

        # Rotational torques and Euler gyroscopic coupling
        tau_phi = l * U2
        tau_theta = l * U3
        tau_psi = U4
        if disturbance_torques is not None:
            tau_phi += disturbance_torques[0]
            tau_theta += disturbance_torques[1]
            tau_psi += disturbance_torques[2]

        p_dot = (tau_phi + q * r * (Iyy - Izz)) / Ixx
        q_dot = (tau_theta + p * r * (Izz - Ixx)) / Iyy
        r_dot = (tau_psi + p * q * (Ixx - Iyy)) / Izz

        return np.array(
            [vx, vy, vz, p, q, r, ax, ay, az, p_dot, q_dot, r_dot],
            dtype=float,
        )

    # ------------------------------------------------------------------ #
    # Geometric-similarity & disturbance copy helpers
    # ------------------------------------------------------------------ #
    def make_scaled_copy(self, mass_factor: float) -> "QuadrotorDynamics":
        """
        Return a new QuadrotorDynamics scaled by constant-density geometric
        similarity:
            m' = lambda * m
            l' = lambda^(1/3) * l
            I' = lambda^(5/3) * I
        """
        if mass_factor <= 0:
            raise ValueError("mass_factor must be positive.")

        m = self.params.mass * mass_factor
        l = self.params.arm_length * (mass_factor ** (1.0 / 3.0))
        inertia_scale = mass_factor ** (5.0 / 3.0)

        new_params = QuadrotorParameters(
            mass=m,
            arm_length=l,
            Ixx=self.params.Ixx * inertia_scale,
            Iyy=self.params.Iyy * inertia_scale,
            Izz=self.params.Izz * inertia_scale,
            gravity=self.params.gravity,
            thrust_coeff=self.params.thrust_coeff,
            drag_coeff=self.params.drag_coeff,
            friction=self.params.friction,
            nominal_mass=m,
            thrust_efficiency=self.params.thrust_efficiency,
        )
        return QuadrotorDynamics(new_params)

    def make_disturbed_copy(
        self,
        payload_pct: float = 0.0,
        thrust_efficiency: float = 1.0,
    ) -> "QuadrotorDynamics":
        """
        Create a physically consistent disturbed plant copy.

        - Extra payload increases actual mass ``m = m_nom * (1 + payload_pct/100)``
          and adds central-payload inertia (modeled conservatively as scaling
          moments of inertia by ``1 + 0.5 * payload_pct/100`` since payload sits
          near the center of mass), while keeping ``nominal_mass`` unchanged so
          motor thrust limits and hover feedforward remain fixed at the unloaded
          airframe rating.
        - Battery voltage sag reduces ``thrust_efficiency``.
        """
        payload_frac = max(0.0, payload_pct / 100.0)
        m_nom = self.params.nominal_mass
        inertia_factor = 1.0 + 0.5 * payload_frac

        new_params = QuadrotorParameters(
            mass=m_nom * (1.0 + payload_frac),
            arm_length=self.params.arm_length,
            Ixx=self.params.Ixx * inertia_factor,
            Iyy=self.params.Iyy * inertia_factor,
            Izz=self.params.Izz * inertia_factor,
            gravity=self.params.gravity,
            thrust_coeff=self.params.thrust_coeff,
            drag_coeff=self.params.drag_coeff,
            friction=self.params.friction,
            nominal_mass=m_nom,
            thrust_efficiency=thrust_efficiency,
        )
        return QuadrotorDynamics(new_params)
