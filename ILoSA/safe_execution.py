"""Live certified-execution layer: Safe-ILoSA driving the robot in real time.

``experiments/safeilosa_core.PaperSafeILoSALayer`` was written for offline
replay.  This module is the hardware adapter that lets it command the arm, so
the certified gains are executed by the closed loop rather than substituted
into someone else's recorded trajectory.

Two things had to exist before this was possible:

* **Independent damping.**  The governor contracts the damping slack,
  ``D_beta = alpha*H + beta*S_D S_D^T``.  The stock controller derives
  ``D = 2*sqrt(K)`` internally, so beta had nothing to act on.  Commands now go
  out on ``/cartesian_impedance_command``, which carries stiffness and damping
  as separate fields.
* **Live governor inputs.**  ``_governor`` needs the Jacobian, the pose error,
  the task velocity and the joint-torque bias.  Those arrive on
  ``/certified_torque_state`` at the control rate.

The uncertified arm is served by :class:`UncertifiedExecution`, which sends
``D = 2*sqrt(K)`` over the same topic.  Both arms therefore travel an
identical command path, so a difference between them cannot be an artefact of
one arm using dynamic_reconfigure and the other a topic.
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - exercised only on the robot
    import rospy
    from franka_human_friendly_controllers.msg import CartesianImpedanceCommand

    IMPEDANCE_COMMAND_AVAILABLE = True
    IMPEDANCE_IMPORT_ERROR = None
except ImportError as error:  # pragma: no cover
    rospy = None
    CartesianImpedanceCommand = None
    IMPEDANCE_COMMAND_AVAILABLE = False
    IMPEDANCE_IMPORT_ERROR = error


COMMAND_TOPIC = "/cartesian_impedance_command"
UNCERTIFIED = 0
CERTIFIED = 1

# The certified layer runs at 100 Hz, so a torque sample older than a few
# control periods describes state the robot has already left.  Presence of a
# retained message is not freshness: the subscriber holds the last one forever.
DEFAULT_MAX_TELEMETRY_AGE_S = 0.05


class ImpedanceCommandPublisher:
    """Publishes stiffness and damping together, once per control step."""

    def __init__(self, topic: str = COMMAND_TOPIC):
        if not IMPEDANCE_COMMAND_AVAILABLE:
            raise RuntimeError(
                "CartesianImpedanceCommand is not importable; rebuild and "
                "re-source the ROS1 workspace: {}".format(IMPEDANCE_IMPORT_ERROR)
            )
        self.publisher = rospy.Publisher(
            topic, CartesianImpedanceCommand, queue_size=1, tcp_nodelay=True
        )
        self.topic = topic

    def send(self, stiffness, damping, nullspace_stiffness, execution_layer) -> None:
        stiffness = np.asarray(stiffness, dtype=float).reshape(6)
        damping = np.asarray(damping, dtype=float).reshape(6)
        if not np.all(np.isfinite(stiffness)) or not np.all(np.isfinite(damping)):
            raise ValueError("refusing to command non-finite impedance")
        if np.any(stiffness < 0.0) or np.any(damping < 0.0):
            raise ValueError("refusing to command negative impedance")
        message = CartesianImpedanceCommand()
        message.header.stamp = rospy.Time.now()
        message.stiffness = stiffness.tolist()
        message.damping = damping.tolist()
        message.nullspace_stiffness = float(nullspace_stiffness)
        message.execution_layer = int(execution_layer)
        self.publisher.publish(message)


class UncertifiedExecution:
    """ILoSA's execution: command the learned intent, double-critical damping.

    This reproduces what the controller computes internally today, but routed
    through the same topic the certified arm uses so the two arms differ only
    in the gains, never in the transport.
    """

    execution_layer = UNCERTIFIED
    label = "ilosa"

    def __init__(self, publisher: ImpedanceCommandPublisher):
        self.publisher = publisher
        self.history: list[dict] = []

    def command(self, stiffness_intent, rotational_stiffness, nullspace_stiffness):
        stiffness_intent = np.asarray(stiffness_intent, dtype=float).reshape(3)
        executed = np.clip(stiffness_intent, 0.0, None)
        damping = 2.0 * np.sqrt(executed)
        rotational = float(rotational_stiffness)
        full_k = np.concatenate((executed, np.full(3, rotational)))
        full_d = np.concatenate((damping, np.full(3, 2.0 * np.sqrt(max(rotational, 0.0)))))
        self.publisher.send(full_k, full_d, nullspace_stiffness, self.execution_layer)
        self.history.append(
            {"intent": stiffness_intent.copy(), "K": executed.copy(),
             "D": damping.copy(), "beta": 1.0, "wrench_clamp_scale": 1.0}
        )
        return executed, damping


class CertifiedExecution:
    """Safe-ILoSA's execution: the certified layer, governor live.

    ``telemetry`` is a :class:`ILoSA.torque_telemetry.TorqueTelemetry` already
    receiving ``/certified_torque_state``.  When a sample is unavailable the
    governor inputs are passed as ``None``, which makes ``_governor`` return
    beta = 1.0 -- the certificate still holds, only the actuator-feasibility
    contraction is skipped for that step.  Those steps are counted and
    reported rather than hidden, because a trial where the governor was mostly
    inactive is not evidence about the governor.
    """

    execution_layer = CERTIFIED
    label = "safeilosa"

    def __init__(self, publisher, telemetry, config, initial_stiffness,
                 shaped_inertia=None, control_steps=None,
                 max_telemetry_age_s=DEFAULT_MAX_TELEMETRY_AGE_S):
        from experiments.safeilosa_core import PaperSafeILoSALayer

        initial = np.asarray(initial_stiffness, dtype=float).reshape(3)
        self.publisher = publisher
        self.telemetry = telemetry
        self.config = config
        self.dimension = 3
        H = np.eye(3) if shaped_inertia is None else np.asarray(shaped_inertia, float)
        if H.shape != (3, 3):
            raise ValueError("shaped_inertia must be 3x3")
        off_diagonal = np.abs(H - np.diag(np.diag(H)))
        # Tolerance admits float round-trip noise but not real coupling.
        if np.any(off_diagonal > 1e-9 * max(1.0, float(np.max(np.abs(H))))):
            # The command transport carries diagonal gains only, and the adapter
            # publishes np.diag(D).  A non-diagonal H produces damping whose
            # off-diagonal entries would be silently dropped on the way to the
            # robot, so the executed impedance would not be the certified one.
            raise ValueError(
                "shaped_inertia must be diagonal: CartesianImpedanceCommand "
                "carries diagonal gains, so off-diagonal damping cannot be sent"
            )
        self.layer = PaperSafeILoSALayer(
            H, np.diag(np.maximum(initial, 1.0)), config
        )
        self.control_steps = control_steps
        self.max_telemetry_age_s = (
            None if max_telemetry_age_s is None else float(max_telemetry_age_s)
        )
        self.step_index = 0
        self.steps_without_telemetry = 0
        self.steps_with_stale_telemetry = 0
        self.steps_infeasible = 0
        self.stale_reason = ""  # set by every _governor_inputs() call
        # Set by :meth:`notify_correction`; consumed by the NEXT command, which
        # matches the GP convention in ``ILoSA.Replay_Control``: a correction
        # lands after the step that was commanded with the pre-correction model,
        # so it first influences the following step.
        self._correction_pending = False
        self.corrections_seen = 0
        self.history: list[dict] = []

    def notify_correction(self) -> None:
        """Record that a user correction landed; the next command adapts.

        Without this the execution layer never sees ``feedback_active=True``,
        the adaptation parameters stay at zero, and the learned factors ``L``
        and ``L_D`` remain identically zero -- which also leaves the governor's
        beta multiplying a zero damping slack, i.e. inert.
        """
        self._correction_pending = True
        self.corrections_seen += 1

    def _governor_inputs(self):
        """Latest Jacobian, error, velocity, bias and limits, or all None.

        Returns ``None`` when the sample is absent, older than
        ``max_telemetry_age_s``, or not finite.  A held message is not a fresh
        measurement, and acting on one would compute a feasibility scale from
        state the robot has already left.  ``self.stale_reason`` records which
        of those applied so the trial record distinguishes them.
        """
        self.stale_reason = ""
        if self.telemetry is None:
            self.stale_reason = "no telemetry"
            return None
        row = self.telemetry.latest_row()
        if row is None:
            self.stale_reason = "no sample"
            return None
        if self.telemetry.tau_limit is None:
            self.stale_reason = "no torque limits"
            return None
        if self.max_telemetry_age_s is not None:
            age = getattr(self.telemetry, "latest_age_s", None)
            if age is None:
                # Fail closed: a freshness budget was requested but this
                # telemetry cannot report age, so the check cannot be made.
                # Skipping it silently would leave the governor unguarded.
                self.stale_reason = "age unavailable"
                return None
            if age > self.max_telemetry_age_s:
                self.stale_reason = "stale ({:.3f} s)".format(age)
                return None
        if not np.all(np.isfinite(row)):
            self.stale_reason = "non-finite sample"
            return None
        if not np.all(np.isfinite(self.telemetry.tau_limit)):
            self.stale_reason = "non-finite torque limits"
            return None
        from ILoSA.torque_telemetry import unpack_rows

        sample = unpack_rows(row.reshape(1, -1))
        return {
            "jacobian": sample["torque_jacobian"][0][:3, :],
            "task_error": sample["torque_cartesian_error"][0][:3],
            "velocity": sample["torque_cartesian_velocity"][0][:3],
            "torque_bias": sample["torque_tau_bias"][0],
            "torque_limits": np.asarray(self.telemetry.tau_limit, dtype=float),
        }

    def command(self, stiffness_intent, rotational_stiffness, nullspace_stiffness):
        stiffness_intent = np.asarray(stiffness_intent, dtype=float).reshape(3)
        inputs = self._governor_inputs()
        if inputs is None:
            self.steps_without_telemetry += 1
            if self.stale_reason.startswith("stale"):
                self.steps_with_stale_telemetry += 1
            inputs = {}
        phase = (
            None
            if not self.control_steps
            else (self.step_index % self.control_steps) / float(self.control_steps)
        )
        feedback_active = self._correction_pending
        self._correction_pending = False
        result = self.layer.step(
            stiffness_intent,
            phase=phase,
            feedback_active=feedback_active,
            **inputs
        )
        diagnostics = result["diagnostics"]
        feasible = bool(
            diagnostics.get("governor_feasible", 1.0)
        ) and bool(diagnostics.get("clamp_feasible", 1.0))
        if inputs and not feasible:
            self.steps_infeasible += 1
        executed = np.diag(result["K"])
        damping = np.diag(result["D"])
        rotational = float(rotational_stiffness)
        full_k = np.concatenate((executed, np.full(3, rotational)))
        full_d = np.concatenate(
            (damping, np.full(3, 2.0 * np.sqrt(max(rotational, 0.0))))
        )
        self.publisher.send(full_k, full_d, nullspace_stiffness, self.execution_layer)
        self.history.append(
            {
                "intent": stiffness_intent.copy(),
                "K": executed.copy(),
                "D": damping.copy(),
                "beta": float(result["beta"]),
                # The wrench clamp and the energy scale are COMPUTED here and
                # are not carried into the published gains or into the C++
                # Cartesian torque law, so no clamping acts on the robot.  The
                # historical key names are kept for downstream consumers; the
                # *_applied companions record that nothing was applied.  See
                # hardware code audit, finding H1, in the main research repo.
                "wrench_clamp_scale": float(result["wrench_clamp_scale"]),
                "wrench_clamp_applied": 0.0,
                "energy_scale": float(result["energy_scale"]),
                "energy_scale_applied": 0.0,
                "feedback_active": float(feedback_active),
                "governor_active": bool(inputs),
                "governor_feasible": float(
                    diagnostics.get("governor_feasible", 1.0)
                ),
                "clamp_feasible": float(diagnostics.get("clamp_feasible", 1.0)),
                "certificate_residual": float(
                    result["diagnostics"]["certificate_stiffness_residual"]
                ),
                "minimum_stiffness_eigenvalue": float(
                    result["diagnostics"]["minimum_stiffness_eigenvalue"]
                ),
            }
        )
        self.step_index += 1
        return executed, damping


def history_arrays(layer) -> dict:
    """Per-step execution record as named arrays, ready for ``np.savez``."""
    history = getattr(layer, "history", [])
    if not history:
        return {}
    arrays = {}
    for key in history[0]:
        arrays["execution_" + key] = np.asarray(
            [entry[key] for entry in history], dtype=float
        )
    return arrays
