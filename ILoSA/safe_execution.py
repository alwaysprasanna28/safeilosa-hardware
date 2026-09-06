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
                 shaped_inertia=None, control_steps=None):
        from experiments.safeilosa_core import PaperSafeILoSALayer

        initial = np.asarray(initial_stiffness, dtype=float).reshape(3)
        self.publisher = publisher
        self.telemetry = telemetry
        self.config = config
        self.dimension = 3
        H = np.eye(3) if shaped_inertia is None else np.asarray(shaped_inertia, float)
        self.layer = PaperSafeILoSALayer(
            H, np.diag(np.maximum(initial, 1.0)), config
        )
        self.control_steps = control_steps
        self.step_index = 0
        self.steps_without_telemetry = 0
        self.history: list[dict] = []

    def _governor_inputs(self):
        """Latest Jacobian, error, velocity, bias and limits, or all None."""
        if self.telemetry is None:
            return None
        row = self.telemetry.latest_row()
        if row is None or self.telemetry.tau_limit is None:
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
            inputs = {}
        phase = (
            None
            if not self.control_steps
            else (self.step_index % self.control_steps) / float(self.control_steps)
        )
        result = self.layer.step(stiffness_intent, phase=phase, **inputs)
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
                "wrench_clamp_scale": float(result["wrench_clamp_scale"]),
                "energy_scale": float(result["energy_scale"]),
                "governor_active": bool(inputs),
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
