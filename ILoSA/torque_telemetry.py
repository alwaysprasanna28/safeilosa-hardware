"""Full-rate joint-torque telemetry capture for Safe-ILoSA hardware sessions.

Kinematics alone cannot support the paper's actuator-feasibility claims: the
torque governor's beta and the wrench clamp's sigma are computed from the
Jacobian, the joint-torque bias, and the joint torque limits, none of which
can be recovered from recorded end-effector poses.  This module subscribes to
the ``/certified_torque_state`` stream published by
``CartesianVariableImpedanceController`` and buffers it in memory.

Two properties matter and drive the design:

* **Rate.** Torque-rate saturation is a per-tick event at 1 kHz.  The ILoSA
  kinesthetic recorder runs at 10 Hz and the interactive controller at 100 Hz,
  so sampling torque on those loops would alias away almost every saturation
  event.  The sink therefore buffers *every* message on the subscriber thread,
  independently of the recording loop, and keeps its own time base.
* **Never disturb control.** The callback does bounded work into a
  pre-allocated array and never touches disk, the network, or a lock held by
  the control loop.  If the buffer limit is reached, capture stops and the
  overflow is reported rather than growing without bound.
"""

from __future__ import annotations

import threading
import time

import numpy as np

try:  # pragma: no cover - exercised only on the robot
    import rospy
    from franka_human_friendly_controllers.msg import CertifiedTorqueState

    TELEMETRY_AVAILABLE = True
    TELEMETRY_IMPORT_ERROR = None
except ImportError as error:  # pragma: no cover
    rospy = None
    CertifiedTorqueState = None
    TELEMETRY_AVAILABLE = False
    TELEMETRY_IMPORT_ERROR = error


TOPIC = "/certified_torque_state"

# Column layout of the packed sample buffer.  Ordering is fixed and must match
# ``unpack``; the limits are omitted because they are constant per session and
# are reported once in the metadata instead.
_VECTOR_FIELDS = (
    ("q", 7),
    ("dq", 7),
    ("tau_J", 7),
    ("tau_J_d", 7),
    ("tau_ext_hat_filtered", 7),
    ("tau_d_unsaturated", 7),
    ("tau_d_commanded", 7),
    ("tau_task", 7),
    ("tau_bias", 7),
    ("jacobian", 42),
    ("cartesian_error", 6),
    ("cartesian_velocity", 6),
    ("wrench_ext", 6),
    ("cartesian_stiffness", 6),
    ("cartesian_damping", 6),
    # Appended rather than placed next to the Jacobian so the packed offsets
    # of the earlier fields stay stable.
    ("mass", 49),
    ("coriolis", 7),
    ("gravity", 7),
)
_SCALAR_FIELDS = (
    "rate_saturated",
    "limit_saturated",
    "max_torque_utilisation",
    "execution_layer",
)
# time_monotonic, time_ros, then the vectors, then the scalars.
_WIDTH = 2 + sum(size for _, size in _VECTOR_FIELDS) + len(_SCALAR_FIELDS)

_CHUNK = 16384
# 4e6 samples is a little over an hour at 1 kHz and roughly 3.6 GB; a session
# that reaches it has gone wrong, and silently filling memory during a robot
# experiment is worse than stopping capture and saying so.
DEFAULT_MAX_SAMPLES = 4_000_000


class TorqueTelemetry:
    """Buffers ``/certified_torque_state`` without touching the control loop."""

    def __init__(self, topic: str = TOPIC, max_samples: int = DEFAULT_MAX_SAMPLES):
        self.topic = topic
        self.max_samples = int(max_samples)
        self._buffer = np.empty((_CHUNK, _WIDTH), dtype=float)
        self._count = 0
        self._recording = False
        self._overflowed = False
        self._lock = threading.Lock()
        self._latest = None
        self._latest_time = None
        self._received_total = 0
        self._first_message_event = threading.Event()
        self._subscriber = None
        # Constant per session; captured from the first message.
        self.tau_limit = None
        self.tau_rate_limit = None

    # -- lifecycle ---------------------------------------------------------

    def connect(self) -> None:
        """Subscribe.  Safe to call once per process, before recording."""
        if not TELEMETRY_AVAILABLE:
            raise RuntimeError(
                "franka_human_friendly_controllers/CertifiedTorqueState is not "
                "importable. Rebuild the ROS1 workspace and re-source it: "
                "{}".format(TELEMETRY_IMPORT_ERROR)
            )
        if self._subscriber is not None:
            return
        # A deep queue absorbs scheduling jitter at 1 kHz; tcp_nodelay keeps
        # the samples from being coalesced into bursts by Nagle's algorithm.
        self._subscriber = rospy.Subscriber(
            self.topic,
            CertifiedTorqueState,
            self._callback,
            queue_size=2000,
            tcp_nodelay=True,
        )

    def wait_for_stream(self, timeout_s: float = 5.0) -> bool:
        """Block until at least one message arrives.  Returns success."""
        return self._first_message_event.wait(timeout=timeout_s)

    def start(self) -> None:
        with self._lock:
            self._count = 0
            self._overflowed = False
            self._recording = True

    def stop(self) -> None:
        with self._lock:
            self._recording = False

    # -- subscriber thread -------------------------------------------------

    def _callback(self, message) -> None:
        now = time.monotonic()
        stamp = message.header.stamp
        row_time = (now, float(stamp.secs) + float(stamp.nsecs) * 1e-9)
        self._received_total += 1
        if self.tau_limit is None:
            self.tau_limit = np.asarray(message.tau_limit, dtype=float)
            self.tau_rate_limit = np.asarray(message.tau_rate_limit, dtype=float)
        self._latest = message
        # Retain WHEN this sample arrived.  ``latest_row`` must not stamp a held
        # message with the time it was read, or a stale sample looks fresh to
        # every consumer that checks its age.
        #
        # These are two assignments, so a reader can pair message N with the
        # timestamp of N+1 and underestimate the age by one message period.
        # That only happens while the callback is firing -- i.e. while the
        # stream is live and nothing is stale.  When the stream stops, both
        # fields freeze together and the reported age is exact, which is the
        # case the freshness check exists for.
        self._latest_time = row_time
        if not self._first_message_event.is_set():
            self._first_message_event.set()
        if not self._recording:
            return
        with self._lock:
            if not self._recording:
                return
            if self._count >= self.max_samples:
                self._overflowed = True
                self._recording = False
                return
            if self._count == len(self._buffer):
                self._buffer = np.concatenate(
                    (self._buffer, np.empty((_CHUNK, _WIDTH), dtype=float)), axis=0
                )
            row = self._buffer[self._count]
            row[0], row[1] = row_time
            offset = 2
            for name, size in _VECTOR_FIELDS:
                row[offset : offset + size] = getattr(message, name)
                offset += size
            row[offset] = float(message.rate_saturated)
            row[offset + 1] = float(message.limit_saturated)
            row[offset + 2] = float(message.max_torque_utilisation)
            row[offset + 3] = float(message.execution_layer)
            self._count += 1

    # -- readers -----------------------------------------------------------

    @property
    def received_total(self) -> int:
        return self._received_total

    @property
    def overflowed(self) -> bool:
        return self._overflowed

    @property
    def latest_age_s(self):
        """Seconds since the retained sample arrived, or ``None`` if none has.

        Callers that act on the sample must check this: the subscriber holds the
        last message indefinitely, so presence is not freshness.
        """
        received = self._latest_time
        if self._latest is None or received is None:
            return None
        return float(time.monotonic() - received[0])

    def latest_row(self):
        """Latest sample as a flat row, or ``None`` before the first message.

        Column 0 is the monotonic time the sample was RECEIVED, not the time
        this method was called, so :attr:`latest_age_s` and any downstream age
        check refer to the sample rather than to the read.

        Used to attach a torque sample to each low-rate kinematic sample so the
        two streams can be cross-checked; the full-rate arrays from
        :meth:`unpack` are what the saturation metrics are computed from.
        """
        message = self._latest
        if message is None:
            return None
        row = np.empty(_WIDTH, dtype=float)
        received = self._latest_time
        if received is None:
            stamp = message.header.stamp
            received = (
                time.monotonic(),
                float(stamp.secs) + float(stamp.nsecs) * 1e-9,
            )
        row[0], row[1] = received
        offset = 2
        for name, size in _VECTOR_FIELDS:
            row[offset : offset + size] = getattr(message, name)
            offset += size
        row[offset] = float(message.rate_saturated)
        row[offset + 1] = float(message.limit_saturated)
        row[offset + 2] = float(message.max_torque_utilisation)
        row[offset + 3] = float(message.execution_layer)
        return row

    def unpack(self, prefix: str = "torque_") -> dict:
        """Return the buffered stream as named arrays ready for ``np.savez``."""
        with self._lock:
            packed = np.array(self._buffer[: self._count], dtype=float, copy=True)
        return unpack_rows(packed, prefix=prefix)


def unpack_rows(packed: np.ndarray, prefix: str = "torque_") -> dict:
    """Split a packed sample block into the named per-field arrays."""
    packed = np.atleast_2d(np.asarray(packed, dtype=float))
    if packed.shape[1] != _WIDTH:
        raise ValueError(
            "packed torque block has width {}, expected {}".format(
                packed.shape[1], _WIDTH
            )
        )
    arrays = {
        prefix + "time_monotonic_s": packed[:, 0],
        prefix + "time_ros_s": packed[:, 1],
    }
    offset = 2
    for name, size in _VECTOR_FIELDS:
        block = packed[:, offset : offset + size]
        if name == "jacobian":
            # libfranka hands out the 6x7 zero Jacobian column-major.
            block = block.reshape(-1, 7, 6).transpose(0, 2, 1)
        elif name == "mass":
            # Symmetric, but unpacked column-major for the same reason.
            block = block.reshape(-1, 7, 7).transpose(0, 2, 1)
        arrays[prefix + name] = block
        offset += size
    arrays[prefix + "rate_saturated"] = packed[:, offset]
    arrays[prefix + "limit_saturated"] = packed[:, offset + 1]
    arrays[prefix + "max_torque_utilisation"] = packed[:, offset + 2]
    arrays[prefix + "execution_layer"] = packed[:, offset + 3]
    return arrays


def stream_health(arrays: dict, prefix: str = "torque_") -> dict:
    """Summarize a captured stream so a bad session is caught at record time."""
    stamps = np.asarray(arrays[prefix + "time_monotonic_s"], dtype=float)
    samples = int(len(stamps))
    if samples < 2:
        return {"samples": samples, "usable": False, "reason": "fewer than two samples"}
    gaps = np.diff(stamps)
    utilisation = np.asarray(arrays[prefix + "max_torque_utilisation"], dtype=float)
    return {
        "samples": samples,
        "usable": True,
        "duration_s": float(stamps[-1] - stamps[0]),
        "measured_rate_hz": float(1.0 / np.mean(gaps)),
        "maximum_gap_s": float(np.max(gaps)),
        "rate_saturated_fraction": float(
            np.mean(np.asarray(arrays[prefix + "rate_saturated"], dtype=float))
        ),
        "limit_saturated_fraction": float(
            np.mean(np.asarray(arrays[prefix + "limit_saturated"], dtype=float))
        ),
        "maximum_torque_utilisation": float(np.max(utilisation)),
        "mean_torque_utilisation": float(np.mean(utilisation)),
    }
