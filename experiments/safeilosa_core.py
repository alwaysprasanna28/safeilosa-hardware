"""Numerical Safe-ILoSA execution layer.

This module is deliberately independent of ROS so the certificate construction
can be unit-tested before it is connected to a robot.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    return 0.5 * (matrix + matrix.T)


def _positive_part(matrix: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetric(matrix))
    return (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T


def _matrix_exponential(matrix: np.ndarray) -> np.ndarray:
    """Small-matrix scaling-and-squaring exponential without SciPy.

    The ROS environment pins an old SciPy while development machines may have
    NumPy 2, so relying on SciPy here makes the safety-critical core fragile.
    The controller only exponentiates 3x3 matrices with a small ``dt``.
    """
    matrix = np.asarray(matrix, dtype=float)
    norm = np.linalg.norm(matrix, ord=np.inf)
    squarings = max(0, int(np.ceil(np.log2(norm / 0.5)))) if norm > 0.5 else 0
    scaled = matrix / (2**squarings)
    result = np.eye(matrix.shape[0])
    term = np.eye(matrix.shape[0])
    for order in range(1, 40):
        term = term @ scaled / order
        result = result + term
        if np.linalg.norm(term, ord=np.inf) < 1e-16:
            break
    for _ in range(squarings):
        result = result @ result
    return result


@dataclass
class SafeILoSAConfig:
    dt: float = 0.01
    alpha: float = 6.0
    gamma: float = 8.0
    damping_margin: float = 5.0
    strict_stiffness_margin: float = 0.0
    min_stiffness: float = 1.0
    max_stiffness: float = 2000.0
    numerical_tolerance: float = 1e-8
    rbf_count: int = 20
    rbf_width: float = 0.05
    eta_stiffness: float = 0.4
    eta_damping: float = 0.2
    adaptation_time_constant: float = 0.1
    phase_rate: float = 0.05
    stiffness_error_gain: float = 1.0
    stiffness_error_limit: float = 100.0
    damping_rate_gain: float = 0.01
    damping_rate_limit: float = 10.0
    anti_windup_decay: float = 2.0
    anti_windup_gain: float = 5.0
    enforce_discrete_certificate: bool = True
    use_certificate_floor: bool = True
    use_square_root: bool = True
    use_governor: bool = True
    use_wrench_clamp: bool = True
    use_anti_windup: bool = True

    # --- Energy governor (Safe-ILoSA-E) --------------------------------------
    # The certificate bounds the impedance and the wrench clamp bounds the force
    # the robot COMMANDS. Neither bounds the force it ARRIVES with. Measured in
    # experiments/mujoco/impact_law.py: against the fragile object, at the declared
    # 15 N budget, the peak contact force is
    #
    #     F_contact  =  8.2 N  +  39.2 N/(m/s) * v
    #
    # -- a quasi-static plateau set by the budget, plus a momentum term. Below
    # 0.15 m/s the object is safe with room to spare; the danger above that is
    # entirely speed. A robot pushed for seconds by a human accumulates exactly
    # that speed, which is why the base method satisfies every guarantee it makes
    # and still destroys the object on 4 of 8 seeds.
    #
    # The remedy is to bound the quantity that actually matters: kinetic energy.
    # Once the energy budget is approached, the DRIVING term of the wrench is faded
    # out while the damping term keeps full authority, so the robot stops pushing
    # and coasts down. The certificate is untouched -- K and D are unchanged, only
    # the commanded force is scaled, exactly as the existing wrench clamp does.
    #
    # energy_budget_J is DERIVED, not tuned: contact reaches the 20 N pop threshold
    # at v = 0.300 m/s, i.e. 0.135 J. A declared 1.5x speed margin gives
    # v_max = 0.20 m/s -> E_max = 0.5 * 3 kg * 0.20^2 = 0.060 J. The nominal cut
    # runs at 0.017 m/s (0.0004 J), 150x below the cap, so the guard is predicted
    # to cost nothing on the task.
    use_energy_governor: bool = False
    energy_budget_J: float = 0.060
    energy_soft_fraction: float = 0.5   # fade begins at half the budget

    def __post_init__(self):
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if not np.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(self.gamma) or self.gamma <= 0.0:
            raise ValueError("gamma must be finite and positive")
        if self.min_stiffness <= 0.0 or self.max_stiffness <= self.min_stiffness:
            raise ValueError("require 0 < min_stiffness < max_stiffness")
        if self.damping_margin <= 0.0:
            raise ValueError("damping_margin must be positive")
        if self.strict_stiffness_margin < 0.0:
            raise ValueError("strict_stiffness_margin cannot be negative")
        if self.rbf_count <= 0 or self.rbf_width <= 0.0:
            raise ValueError("RBF count and width must be positive")


class SafeILoSALayer:
    """Evolve executed stiffness while enforcing the continuous KB residual.

    The first experimental implementation uses constant
    ``D = alpha * H + damping_margin * I``. This removes the ambiguous learned
    damping floor and beta-dot terms from the paper while retaining the core
    intent/execution decoupling. ``Gamma = gamma * I`` is used so diagonal
    stiffness intent remains diagonal for the existing Franka controller.

    The matrix-exponential update integrates ``Q_dot = U Q`` using
    ``exp(U * dt)`` (without the extra 1/2 factor present in the manuscript).
    """

    def __init__(
        self,
        inertia: np.ndarray,
        initial_stiffness: np.ndarray,
        config: Optional[SafeILoSAConfig] = None,
    ):
        self.config = config or SafeILoSAConfig()
        self.H = _symmetric(np.asarray(inertia, dtype=float))
        self.dimension = self.H.shape[0]
        if self.H.shape != (self.dimension, self.dimension):
            raise ValueError("inertia must be square")
        if np.min(np.linalg.eigvalsh(self.H)) <= 0:
            raise ValueError("inertia must be positive definite")

        initial = self._as_matrix(initial_stiffness)
        if np.min(np.linalg.eigvalsh(initial)) <= 0:
            raise ValueError("initial_stiffness must be positive definite")
        self.Q = np.linalg.cholesky(initial).T
        self.K = self.Q.T @ self.Q
        self.D = (
            self.config.alpha * self.H
            + self.config.damping_margin * np.eye(self.dimension)
        )
        self.K_dot = np.zeros_like(self.K)
        self.last_intent = self.K.copy()
        self.last_diagnostics: Dict[str, float] = {}

    def _as_matrix(self, value: np.ndarray) -> np.ndarray:
        value = np.asarray(value, dtype=float)
        if value.ndim == 1:
            value = np.diag(value)
        if value.shape != (self.dimension, self.dimension):
            raise ValueError(
                "gain has shape {}, expected {}".format(
                    value.shape, (self.dimension, self.dimension)
                )
            )
        return _symmetric(value)

    def step(self, stiffness_intent: np.ndarray) -> Dict[str, np.ndarray]:
        intent = self._as_matrix(stiffness_intent)
        intent_eigenvalues, intent_vectors = np.linalg.eigh(intent)
        clipped_intent = (
            intent_vectors
            * np.clip(
                intent_eigenvalues,
                self.config.min_stiffness,
                self.config.max_stiffness,
            )
        ) @ intent_vectors.T

        gamma = self.config.gamma
        alpha = self.config.alpha
        previous_K = self.K.copy()
        tracking_flow = gamma * (previous_K - clipped_intent)
        # D is constant, hence D_dot = 0.
        unconstrained_residual = -tracking_flow - 2.0 * alpha * previous_K
        certificate_floor = _positive_part(unconstrained_residual)
        slack = (
            certificate_floor
            + self.config.strict_stiffness_margin * np.eye(self.dimension)
        )
        R = tracking_flow + slack
        requested_K_dot = -_symmetric(R)

        # Q is upper triangular and K = Q.T Q.
        inverse_Q = np.linalg.inv(self.Q)
        M = -np.linalg.inv(self.Q.T) @ R @ inverse_Q
        M = _symmetric(M)
        U = np.triu(M) - 0.5 * np.diag(np.diag(M))
        self.Q = _matrix_exponential(U * self.config.dt) @ self.Q
        self.K = _symmetric(self.Q.T @ self.Q)

        sampled_K_dot = (self.K - previous_K) / self.config.dt
        # The requested continuous flow is used in the construction. The
        # sampled-data residual is also returned so finite-step violations are
        # visible rather than hidden.
        self.K_dot = requested_K_dot
        self.last_intent = clipped_intent
        stiffness_residual = self.K_dot - 2.0 * alpha * previous_K
        sampled_stiffness_residual = sampled_K_dot - 2.0 * alpha * previous_K
        damping_residual = alpha * self.H - self.D
        self.last_diagnostics = {
            "certificate_stiffness_residual": float(
                np.max(np.linalg.eigvalsh(stiffness_residual))
            ),
            "sampled_certificate_stiffness_residual": float(
                np.max(np.linalg.eigvalsh(sampled_stiffness_residual))
            ),
            "certificate_damping_residual": float(
                np.max(np.linalg.eigvalsh(damping_residual))
            ),
            "minimum_stiffness_eigenvalue": float(
                np.min(np.linalg.eigvalsh(self.K))
            ),
            "maximum_stiffness_eigenvalue": float(
                np.max(np.linalg.eigvalsh(self.K))
            ),
            "stiffness_condition_number": float(np.linalg.cond(self.K)),
            "damping_margin_eigenvalue": float(
                np.min(np.linalg.eigvalsh(self.D - alpha * self.H))
            ),
            "intent_execution_error_fro": float(
                np.linalg.norm(clipped_intent - self.K, ord="fro")
            ),
        }
        return {
            "K": self.K.copy(),
            "D": self.D.copy(),
            "K_dot": self.K_dot.copy(),
            "sampled_K_dot": sampled_K_dot,
            "intent": clipped_intent.copy(),
            "certificate_floor": certificate_floor,
            "certificate_residual_matrix": stiffness_residual,
            "sampled_certificate_residual_matrix": sampled_stiffness_residual,
            "diagnostics": dict(self.last_diagnostics),
        }


def _symmetric_vector(matrix: np.ndarray) -> np.ndarray:
    indices = np.tril_indices(matrix.shape[0])
    return np.asarray(matrix)[indices]


def _lower_triangular(vector: np.ndarray, dimension: int) -> np.ndarray:
    result = np.zeros((dimension, dimension))
    result[np.tril_indices(dimension)] = vector
    return result


def _normalized_rbf(phase: float, count: int, width: float) -> np.ndarray:
    centers = np.linspace(0.0, 1.0, count, endpoint=False)
    # Periodic phase distance is required for cyclic tasks.
    distance = np.abs(float(phase) % 1.0 - centers)
    distance = np.minimum(distance, 1.0 - distance)
    values = np.exp(-0.5 * np.square(distance / width))
    return values / max(float(np.sum(values)), np.finfo(float).eps)


def _feasible_scale(
    offset: np.ndarray,
    direction: np.ndarray,
    limits: np.ndarray,
) -> tuple:
    """``(scale, feasible)`` for |offset + scale*direction| <= limits.

    A returned scale of 0.0 is ambiguous on its own: it is the answer both when
    scale 0 is feasible (the offset alone already fits) and when NO scale in
    [0, 1] fits at all.  The second case means the commanded torque exceeds the
    declared limit however the slack is contracted, which is an infeasibility to
    report, not a successful contraction.  The boolean separates them.
    """
    lower, upper = 0.0, 1.0
    for base, slope, limit in zip(offset, direction, limits):
        if abs(slope) < 1e-12:
            if abs(base) > limit:
                return 0.0, False
            continue
        first = (-limit - base) / slope
        second = (limit - base) / slope
        joint_lower, joint_upper = sorted((first, second))
        lower = max(lower, joint_lower)
        upper = min(upper, joint_upper)
    if lower > upper or upper < 0.0:
        return 0.0, False
    return float(np.clip(upper, 0.0, 1.0)), True


def _maximum_feasible_scale(
    offset: np.ndarray,
    direction: np.ndarray,
    limits: np.ndarray,
) -> float:
    """Largest scale in [0, 1] satisfying |offset + scale*direction| <= limits.

    Kept for callers that only need the scale.  Prefer :func:`_feasible_scale`
    when the difference between "contracted to zero" and "infeasible" matters.
    """
    return _feasible_scale(offset, direction, limits)[0]


def _project_between_spd_bounds(
    candidate: np.ndarray,
    upper_bound: np.ndarray,
    lower_eigenvalue: float,
) -> np.ndarray:
    """Project a symmetric candidate into ``lower*I <= X <= upper_bound``.

    The projection is performed in coordinates whitened by
    ``upper_bound-lower*I``. It is deterministic and preserves symmetry.
    """
    dimension = candidate.shape[0]
    lower = lower_eigenvalue * np.eye(dimension)
    available = _symmetric(upper_bound - lower)
    values, vectors = np.linalg.eigh(available)
    if np.min(values) <= 0.0:
        raise ValueError("discrete certificate has no positive-definite solution")
    root = (vectors * np.sqrt(values)) @ vectors.T
    inverse_root = (vectors * (1.0 / np.sqrt(values))) @ vectors.T
    normalized = _symmetric(inverse_root @ (candidate - lower) @ inverse_root)
    normalized_values, normalized_vectors = np.linalg.eigh(normalized)
    clipped = (normalized_vectors * np.clip(
        normalized_values, 0.0, 1.0
    )) @ normalized_vectors.T
    return _symmetric(lower + root @ clipped @ root)


class PositiveDefiniteLowPass:
    """First-order low-pass baseline that cannot lose positive definiteness."""

    def __init__(self, initial: np.ndarray, dt: float, time_constant: float):
        self.value = _symmetric(np.asarray(initial, dtype=float))
        if np.min(np.linalg.eigvalsh(self.value)) <= 0.0:
            raise ValueError("initial gain must be positive definite")
        self.weight = float(np.clip(dt / max(time_constant, dt), 0.0, 1.0))

    def step(self, intent: np.ndarray) -> np.ndarray:
        intent = _symmetric(np.asarray(intent, dtype=float))
        if np.min(np.linalg.eigvalsh(intent)) <= 0.0:
            raise ValueError("low-pass intent must be positive definite")
        self.value = _symmetric(
            (1.0 - self.weight) * self.value + self.weight * intent
        )
        return self.value.copy()


class PaperSafeILoSALayer(SafeILoSALayer):
    """Complete executable interpretation of paper Equations (7)--(17).

    Two corrections are explicit:

    * ``epsilon*I`` is added outside the learned damping factor, because an
      unconstrained RBF factor cannot guarantee ``S_D S_D.T >= epsilon*I``.
    * ``exp(U*dt)`` is used because the derived flow is ``Q_dot = U Q``.

    The paper does not specify dimensions for damping adaptation. Here both
    damping and stiffness use phase-indexed lower-triangular factors. The
    governor is recomputed using the *executed*
    damping derivative, including beta changes, so the residual is not based on
    the invalid assumption beta_dot=0.
    """

    def __init__(
        self,
        inertia: np.ndarray,
        initial_stiffness: np.ndarray,
        config: Optional[SafeILoSAConfig] = None,
    ):
        super().__init__(inertia, initial_stiffness, config)
        count = self.config.rbf_count
        triangular_size = self.dimension * (self.dimension + 1) // 2
        self.theta_K = np.zeros((count, triangular_size))
        self.theta_D = np.zeros((count, triangular_size))
        self.filtered_theta_K_dot = np.zeros_like(self.theta_K)
        self.filtered_theta_D_dot = np.zeros_like(self.theta_D)
        self.phase = 0.0
        self.beta = 1.0
        self.wrench_clamp_scale = 1.0
        # Whether the last evaluation found ANY admissible scale.  A scale of
        # 0.0 with feasible=False is an unmet torque limit, not a contraction.
        self.governor_feasible = True
        self.clamp_feasible = True
        self.anti_windup_state = 0.0
        self.previous_executed_D = self.D.copy()

    def _adapt_parameters(
        self,
        phase_features: np.ndarray,
        intent: np.ndarray,
        feedback_active: bool,
    ) -> None:
        config = self.config
        if feedback_active:
            stiffness_error = _symmetric_vector(intent - self.K)
            stiffness_signal = np.clip(
                config.stiffness_error_gain * stiffness_error,
                -config.stiffness_error_limit,
                config.stiffness_error_limit,
            )
            target_K_dot = (
                config.eta_stiffness
                * np.outer(phase_features, stiffness_signal)
            )
            damping_signal = np.clip(
                config.damping_rate_gain * np.linalg.norm(self.K_dot, ord="fro"),
                0.0,
                config.damping_rate_limit,
            )
            identity_direction = _symmetric_vector(np.eye(self.dimension))
            target_D_dot = (
                config.eta_damping
                * np.outer(phase_features, damping_signal * identity_direction)
            )
        else:
            target_K_dot = np.zeros_like(self.theta_K)
            target_D_dot = np.zeros_like(self.theta_D)

        coefficient = min(
            1.0, config.dt / max(config.adaptation_time_constant, config.dt)
        )
        self.filtered_theta_K_dot += coefficient * (
            target_K_dot - self.filtered_theta_K_dot
        )
        self.filtered_theta_D_dot += coefficient * (
            target_D_dot - self.filtered_theta_D_dot
        )
        self.theta_K += config.dt * self.filtered_theta_K_dot
        self.theta_D += config.dt * self.filtered_theta_D_dot

    def _phase_factors(self, phase: float):
        features = _normalized_rbf(
            phase, self.config.rbf_count, self.config.rbf_width
        )
        margin_vector = features @ self.theta_K
        L = _lower_triangular(margin_vector, self.dimension)
        damping_vector = features @ self.theta_D
        damping_factor = _lower_triangular(damping_vector, self.dimension)
        return features, L, damping_factor

    def _governor(
        self,
        base_D: np.ndarray,
        extra_D: np.ndarray,
        task_error: Optional[np.ndarray],
        velocity: Optional[np.ndarray],
        jacobian: Optional[np.ndarray],
        torque_bias: Optional[np.ndarray],
        torque_limits: Optional[np.ndarray],
    ) -> float:
        if any(
            value is None
            for value in (
                task_error,
                velocity,
                jacobian,
                torque_bias,
                torque_limits,
            )
        ):
            return 1.0
        error = np.asarray(task_error, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        jacobian = np.asarray(jacobian, dtype=float)
        bias = np.asarray(torque_bias, dtype=float)
        limits = np.asarray(torque_limits, dtype=float)
        force_offset = -self.K @ error - base_D @ velocity
        force_direction = -extra_D @ velocity
        torque_offset = jacobian.T @ force_offset + bias
        torque_direction = jacobian.T @ force_direction
        scale, feasible = _feasible_scale(torque_offset, torque_direction, limits)
        self.governor_feasible = feasible
        return scale

    def _energy_scale(self, velocity) -> tuple:
        """Fade the driving wrench as the task-space kinetic energy fills its budget.

        Returns ``(scale, energy)``. ``scale`` multiplies ONLY the stiffness term
        of the commanded wrench; the damping term keeps full authority, so an
        over-energetic robot stops pushing and is bled down rather than merely
        stopping its acceleration.

        This does not touch K, D, or the certificate: it is a bound on the force
        the robot is allowed to *put in*, in the same family as the wrench clamp.
        """
        config = self.config
        if velocity is None:
            return 1.0, 0.0
        v = np.asarray(velocity, dtype=float).reshape(-1)
        energy = 0.5 * float(v @ self.H @ v)
        if not config.use_energy_governor:
            return 1.0, energy

        soft = config.energy_soft_fraction * config.energy_budget_J
        if energy <= soft:
            return 1.0, energy
        span = max(config.energy_budget_J - soft, config.numerical_tolerance)
        scale = float(np.clip((config.energy_budget_J - energy) / span, 0.0, 1.0))
        return scale, energy

    def _clamp_scale(
        self,
        K: np.ndarray,
        D: np.ndarray,
        task_error: Optional[np.ndarray],
        velocity: Optional[np.ndarray],
        jacobian: Optional[np.ndarray],
        torque_bias: Optional[np.ndarray],
        torque_limits: Optional[np.ndarray],
        energy_scale: float = 1.0,
    ) -> float:
        if any(
            value is None
            for value in (
                task_error,
                velocity,
                jacobian,
                torque_bias,
                torque_limits,
            )
        ):
            return 1.0
        # The clamp must bound the force that is ACTUALLY commanded, which means
        # it has to see the energy governor's fade. Composing the force here
        # without it, and applying the fade afterwards, silently breaks the wrench
        # guarantee: the stiffness and damping terms partially cancel, so scaling
        # only the stiffness term down can make the RESULTANT larger. Measured:
        # 15.0 N -> 17.5 N on 5 of 8 seeds, against a 15 N budget.
        task_force = (
            -energy_scale * (K @ np.asarray(task_error, dtype=float))
            - D @ np.asarray(velocity, dtype=float)
        )
        task_torque = np.asarray(jacobian, dtype=float).T @ task_force
        scale, feasible = _feasible_scale(
            np.asarray(torque_bias, dtype=float),
            task_torque,
            np.asarray(torque_limits, dtype=float),
        )
        self.clamp_feasible = feasible
        return scale

    def step(
        self,
        stiffness_intent: np.ndarray,
        phase: Optional[float] = None,
        feedback_active: bool = False,
        task_error: Optional[np.ndarray] = None,
        velocity: Optional[np.ndarray] = None,
        jacobian: Optional[np.ndarray] = None,
        torque_bias: Optional[np.ndarray] = None,
        torque_limits: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        config = self.config
        if phase is None:
            self.phase = (self.phase + config.phase_rate * config.dt) % 1.0
        else:
            self.phase = float(phase) % 1.0

        intent = self._as_matrix(stiffness_intent)
        values, vectors = np.linalg.eigh(intent)
        intent = (vectors * np.clip(
            values, config.min_stiffness, config.max_stiffness
        )) @ vectors.T

        features, _, _ = self._phase_factors(self.phase)
        self._adapt_parameters(features, intent, feedback_active)
        _, L, damping_factor = self._phase_factors(self.phase)

        base_D = config.alpha * self.H + config.damping_margin * np.eye(
            self.dimension
        )
        extra_D = damping_factor @ damping_factor.T
        self.governor_feasible = True
        self.beta = (
            self._governor(
                base_D,
                extra_D,
                task_error,
                velocity,
                jacobian,
                torque_bias,
                torque_limits,
            )
            if config.use_governor
            else 1.0
        )
        desired_D = base_D + self.beta * extra_D
        executed_D = desired_D
        damping_rate_scale = 1.0
        if config.enforce_discrete_certificate:
            # A positive K_{k+1} satisfying the sampled certificate exists only
            # if this upper bound remains above the configured K floor.
            while damping_rate_scale > 1e-8:
                executed_D = self.previous_executed_D + damping_rate_scale * (
                    desired_D - self.previous_executed_D
                )
                candidate_D_dot = (
                    executed_D - self.previous_executed_D
                ) / config.dt
                current_K = self.K.copy()
                certificate_upper = current_K + config.dt * (
                    2.0 * config.alpha * current_K
                    - config.alpha * candidate_D_dot
                    - config.strict_stiffness_margin
                    * np.eye(self.dimension)
                )
                if (
                    np.min(np.linalg.eigvalsh(certificate_upper))
                    > config.min_stiffness + config.numerical_tolerance
                ):
                    break
                damping_rate_scale *= 0.5
            if damping_rate_scale <= 1e-8:
                executed_D = self.previous_executed_D.copy()
        D_dot = (executed_D - self.previous_executed_D) / config.dt

        previous_K = self.K.copy()
        Gamma = config.gamma * np.eye(self.dimension)
        tracking_flow = _symmetric(Gamma @ (previous_K - intent))
        A = -tracking_flow + config.alpha * D_dot - 2.0 * config.alpha * previous_K
        certificate_floor = (
            _positive_part(A)
            if config.use_certificate_floor
            else np.zeros_like(A)
        )

        if config.use_anti_windup:
            self.anti_windup_state = max(
                0.0,
                self.anti_windup_state
                + config.dt
                * (
                    (1.0 - self.wrench_clamp_scale)
                    - config.anti_windup_decay * self.anti_windup_state
                ),
            )
        else:
            self.anti_windup_state = 0.0
        anti_windup_contraction = 1.0 / (
            1.0 + config.anti_windup_gain * self.anti_windup_state
        )
        discretionary_slack = (
            self.beta
            * anti_windup_contraction
            * (L @ L.T)
        )
        slack = (
            certificate_floor
            + discretionary_slack
            + config.strict_stiffness_margin * np.eye(self.dimension)
        )
        R = tracking_flow + slack
        requested_K_dot = -_symmetric(R)

        if config.use_square_root:
            inverse_Q = np.linalg.inv(self.Q)
            M = _symmetric(-np.linalg.inv(self.Q.T) @ R @ inverse_Q)
            U = np.triu(M) - 0.5 * np.diag(np.diag(M))
            candidate_Q = _matrix_exponential(U * config.dt) @ self.Q
            candidate_K = _symmetric(candidate_Q.T @ candidate_Q)
        else:
            candidate_K = _symmetric(previous_K + config.dt * requested_K_dot)

        if config.enforce_discrete_certificate:
            discrete_upper = previous_K + config.dt * (
                2.0 * config.alpha * previous_K
                - config.alpha * D_dot
                - config.strict_stiffness_margin * np.eye(self.dimension)
            )
            maximum_gain = config.max_stiffness * np.eye(self.dimension)
            discrete_upper = _symmetric(
                maximum_gain
                - _positive_part(maximum_gain - discrete_upper)
            )
            self.K = _project_between_spd_bounds(
                candidate_K,
                discrete_upper,
                config.min_stiffness,
            )
            self.Q = np.linalg.cholesky(self.K).T
        else:
            self.K = candidate_K
            if np.min(np.linalg.eigvalsh(self.K)) > 0.0:
                self.Q = np.linalg.cholesky(self.K).T
        sampled_K_dot = (self.K - previous_K) / config.dt

        energy_scale, kinetic_energy = self._energy_scale(velocity)
        self.clamp_feasible = True
        self.wrench_clamp_scale = (
            self._clamp_scale(
                self.K,
                executed_D,
                task_error,
                velocity,
                jacobian,
                torque_bias,
                torque_limits,
                energy_scale,
            )
            if config.use_wrench_clamp
            else 1.0
        )
        requested_continuous_residual = (
            requested_K_dot
            + config.alpha * D_dot
            - 2.0 * config.alpha * previous_K
        )
        executed_residual = (
            sampled_K_dot
            + config.alpha * D_dot
            - 2.0 * config.alpha * previous_K
        )
        damping_residual = config.alpha * self.H - executed_D

        self.K_dot = sampled_K_dot
        self.D = executed_D
        self.previous_executed_D = executed_D.copy()
        self.last_intent = intent
        self.last_diagnostics = {
            "kinetic_energy_J": kinetic_energy,
            "energy_scale": energy_scale,
            "governor_feasible": float(self.governor_feasible),
            "clamp_feasible": float(self.clamp_feasible),
            "certificate_stiffness_residual": float(
                np.max(np.linalg.eigvalsh(executed_residual))
            ),
            "sampled_certificate_stiffness_residual": float(
                np.max(np.linalg.eigvalsh(executed_residual))
            ),
            "requested_certificate_stiffness_residual": float(
                np.max(np.linalg.eigvalsh(requested_continuous_residual))
            ),
            "certificate_damping_residual": float(
                np.max(np.linalg.eigvalsh(damping_residual))
            ),
            "minimum_stiffness_eigenvalue": float(
                np.min(np.linalg.eigvalsh(self.K))
            ),
            "maximum_stiffness_eigenvalue": float(
                np.max(np.linalg.eigvalsh(self.K))
            ),
            "stiffness_condition_number": float(np.linalg.cond(self.K)),
            "damping_margin_eigenvalue": float(
                np.min(np.linalg.eigvalsh(executed_D - config.alpha * self.H))
            ),
            "intent_execution_error_fro": float(
                np.linalg.norm(intent - self.K, ord="fro")
            ),
        }
        return {
            "K": self.K.copy(),
            "D": self.D.copy(),
            "K_dot": requested_K_dot,
            "executed_K_dot": sampled_K_dot,
            "D_dot": D_dot,
            "sampled_K_dot": sampled_K_dot,
            "intent": intent,
            "certificate_floor": certificate_floor,
            "certificate_residual_matrix": executed_residual,
            "sampled_certificate_residual_matrix": executed_residual,
            "requested_certificate_residual_matrix": requested_continuous_residual,
            "discretionary_slack": discretionary_slack,
            "A": A,
            "L": L,
            "phase_features": features,
            "theta_K": self.theta_K.copy(),
            "theta_D": self.theta_D.copy(),
            "beta": self.beta,
            "wrench_clamp_scale": self.wrench_clamp_scale,
            "energy_scale": energy_scale,
            "kinetic_energy_J": kinetic_energy,
            "anti_windup_state": self.anti_windup_state,
            "damping_rate_scale": damping_rate_scale,
            "diagnostics": dict(self.last_diagnostics),
        }
