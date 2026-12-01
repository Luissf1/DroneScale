"""
Particle Swarm Optimization for 12-Parameter Quadrotor PID Tuning
=================================================================

Implements inertia-weighted Particle Swarm Optimization (PSO) with:
    1. Per-dimension stochastic cognitive/social updates using an isolated
       ``numpy.random.Generator`` (no global RNG side effects).
    2. Non-zero initial particle velocities for rapid early exploration.
    3. Size-aware search bounds (``PSOBounds.scaled_for()``) so target
       quadrotor variants (0.5x–5.0x) are never artificially trapped inside
       the 1.0x baseline box.
    4. Optional vectorized ``batch_fitness_func`` interface for evaluating
       an entire swarm simultaneously (~50-100x speedup with Simulator.simulate_batch).

Author: Luis Adrian Silva Reyes
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from src.scaling.scaling_laws import ScalingLaw


@dataclass
class PSOConfig:
    """PSO algorithm hyperparameters."""

    swarm_size: int = 50
    max_iterations: int = 100
    inertia_max: float = 0.7
    inertia_min: float = 0.4
    cognitive_coeff: float = 1.7
    social_coeff: float = 1.7
    velocity_max: float = 0.2
    num_runs: int = 30


@dataclass
class PSOBounds:
    """
    Variable bounds for 12 PID gains [Kp_z, Ki_z, Kd_z, ..., Kd_psi].

    Default bounds correspond to the 1.0x nominal baseline quadrotor with
    wide margins so the optimal interior solution does not saturate against
    box boundaries. Use ``PSOBounds.scaled_for(...)`` to obtain physically
    consistent bounds for other quadrotor sizes.
    """

    lower: Optional[np.ndarray] = None
    upper: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.lower is None:
            self.lower = np.array(
                [
                    1.0, 0.05, 0.5,     # Altitude [Kp, Ki, Kd]
                    0.5, 0.01, 0.2,     # Roll
                    0.5, 0.01, 0.2,     # Pitch
                    0.5, 0.01, 0.2,     # Yaw
                ],
                dtype=float,
            )
        else:
            self.lower = np.asarray(self.lower, dtype=float)

        if self.upper is None:
            self.upper = np.array(
                [
                    25.0, 6.0, 12.0,    # Altitude
                    20.0, 4.0, 8.0,     # Roll
                    20.0, 4.0, 8.0,     # Pitch
                    20.0, 4.0, 8.0,     # Yaw
                ],
                dtype=float,
            )
        else:
            self.upper = np.asarray(self.upper, dtype=float)

        if np.any(self.lower >= self.upper):
            raise ValueError("All lower bounds must be strictly less than upper bounds.")

    @classmethod
    def scaled_for(
        cls,
        target_mass: float,
        target_arm_length: float,
        target_inertia: Optional[np.ndarray] = None,
        base_mass: float = 1.0,
        base_arm_length: float = 0.25,
        base_inertia: Optional[np.ndarray] = None,
        mode: str = "dynamic",
    ) -> "PSOBounds":
        """
        Return search bounds scaled from the nominal 1.0x box to a target
        quadrotor size using the exact axis-specific scaling multipliers.

        This guarantees fair, unclipped PSO re-optimization at 0.5x, 2.0x,
        and 5.0x without trapping larger platforms against the 1.0x ceiling.
        """
        base = cls()
        scaler = ScalingLaw(
            source_mass=base_mass,
            source_arm_length=base_arm_length,
            source_inertia=base_inertia,
            mode=mode,
        )
        lower_s = scaler.scale_gains(
            base.lower, target_mass, target_arm_length, target_inertia=target_inertia
        )
        upper_s = scaler.scale_gains(
            base.upper, target_mass, target_arm_length, target_inertia=target_inertia
        )
        return cls(lower=lower_s, upper=upper_s)


class PSOOptimizer:
    """Particle Swarm Optimization for 12-parameter PID gain tuning."""

    def __init__(
        self,
        config: PSOConfig,
        bounds: PSOBounds,
        fitness_func: Optional[Callable[[np.ndarray], float]] = None,
        batch_fitness_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        if fitness_func is None and batch_fitness_func is None:
            raise ValueError("Provide either fitness_func or batch_fitness_func.")

        self.config = config
        self.bounds = bounds
        self.fitness_func = fitness_func
        self.batch_fitness_func = batch_fitness_func
        self.n_vars = len(bounds.lower)

        self.best_position: Optional[np.ndarray] = None
        self.best_fitness: float = float("inf")
        self.convergence_history: List[float] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def optimize(self, seed: int = 42) -> Tuple[np.ndarray, float, List[float]]:
        """Run a single seeded PSO optimization."""
        rng = np.random.default_rng(seed)
        span = self.bounds.upper - self.bounds.lower
        vel_max = self.config.velocity_max * span

        positions, velocities, pbest_pos, pbest_fit = self._init_swarm(rng, span)

        best_idx = int(np.argmin(pbest_fit))
        gbest_pos = pbest_pos[best_idx].copy()
        gbest_fit = float(pbest_fit[best_idx])

        convergence: List[float] = [gbest_fit]

        for iteration in range(self.config.max_iterations):
            w = self._compute_inertia(iteration)

            # Vectorized per-dimension stochastic updates (eliminates line-search bias)
            r1 = rng.random((self.config.swarm_size, self.n_vars))
            r2 = rng.random((self.config.swarm_size, self.n_vars))

            cognitive = self.config.cognitive_coeff * r1 * (pbest_pos - positions)
            social = self.config.social_coeff * r2 * (gbest_pos[None, :] - positions)
            velocities = np.clip(w * velocities + cognitive + social, -vel_max, vel_max)

            positions = np.clip(
                positions + velocities,
                self.bounds.lower,
                self.bounds.upper,
            )

            # Evaluate entire swarm (vectorized batch or scalar fallback)
            fitnesses = self._evaluate_swarm(positions)

            improved = fitnesses < pbest_fit
            pbest_pos[improved] = positions[improved]
            pbest_fit[improved] = fitnesses[improved]

            cur_best_idx = int(np.argmin(pbest_fit))
            if pbest_fit[cur_best_idx] < gbest_fit:
                gbest_fit = float(pbest_fit[cur_best_idx])
                gbest_pos = pbest_pos[cur_best_idx].copy()

            convergence.append(gbest_fit)

        self.best_position = gbest_pos
        self.best_fitness = gbest_fit
        self.convergence_history = convergence
        return gbest_pos, gbest_fit, convergence

    def optimize_multiple_runs(
        self, num_runs: Optional[int] = None
    ) -> Tuple[np.ndarray, float, List[List[float]]]:
        """
        Run PSO across multiple deterministic seeds (42 .. 42+num_runs-1)
        and return the globally best position, its fitness, and all histories.
        """
        if num_runs is None:
            num_runs = self.config.num_runs

        best_pos = None
        best_fit = float("inf")
        all_convergence: List[List[float]] = []

        for run in range(num_runs):
            pos, fit, conv = self.optimize(seed=42 + run)
            all_convergence.append(conv)
            if fit < best_fit:
                best_fit = fit
                best_pos = pos.copy()

        self.best_position = best_pos
        self.best_fitness = best_fit
        return best_pos, best_fit, all_convergence

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _evaluate_swarm(self, positions: np.ndarray) -> np.ndarray:
        if self.batch_fitness_func is not None:
            return np.asarray(self.batch_fitness_func(positions), dtype=float)
        return np.array(
            [float(self.fitness_func(positions[i])) for i in range(len(positions))],
            dtype=float,
        )

    def _init_swarm(
        self,
        rng: np.random.Generator,
        span: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        positions = rng.uniform(
            self.bounds.lower,
            self.bounds.upper,
            size=(self.config.swarm_size, self.n_vars),
        )
        # Small non-zero initial velocities promote exploration from iteration 0
        velocities = rng.uniform(
            -0.1 * span,
            0.1 * span,
            size=(self.config.swarm_size, self.n_vars),
        )
        pbest_fit = self._evaluate_swarm(positions)
        pbest_pos = positions.copy()
        return positions, velocities, pbest_pos, pbest_fit

    def _compute_inertia(self, iteration: int) -> float:
        return (
            self.config.inertia_max
            - (self.config.inertia_max - self.config.inertia_min)
            * (iteration / max(1, self.config.max_iterations))
        )
