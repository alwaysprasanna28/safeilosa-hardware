#!/usr/bin/env python3
"""Pre-flight check that /certified_torque_state is live and well formed.

Run this once before every collection session.  The previous hardware runs
produced fifty demonstrations per task that turned out to be kinematics only,
which cost the paper its torque-saturation and certificate-violation columns;
this check exists so that failure is caught in ten seconds instead of after a
session.

It verifies, without moving the robot:

* the message type is importable, i.e. the workspace was rebuilt;
* messages are arriving, and at what rate;
* ``tau_task + tau_bias == tau_d_unsaturated``, so the governor's torque
  decomposition is intact;
* the Jacobian is full rank and consistent with a 6x7 arm;
* the reported torque limits are sane.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument(
        "--minimum-rate-hz",
        type=float,
        default=90.0,
        help=(
            "fail below this measured rate. The default tolerates a "
            "torque_publish_divider of 10; raise it to ~900 when collecting "
            "at the full 1 kHz."
        ),
    )
    arguments = parser.parse_args()

    import rospy

    from ILoSA.torque_telemetry import TorqueTelemetry, stream_health

    rospy.init_node("safeilosa_check_torque_stream", anonymous=True)
    telemetry = TorqueTelemetry()
    telemetry.connect()
    print("waiting for {} ...".format(telemetry.topic))
    if not telemetry.wait_for_stream(timeout_s=10.0):
        raise SystemExit(
            "FAIL: no message on {}.\n"
            "  - is cartesian_variable_impedance_controller running?\n"
            "  - was the workspace rebuilt after adding CertifiedTorqueState?\n"
            "  - is publish_certified_torque set to false?".format(telemetry.topic)
        )

    telemetry.start()
    deadline = time.monotonic() + arguments.duration
    while time.monotonic() < deadline and not rospy.is_shutdown():
        rospy.sleep(0.1)
    telemetry.stop()

    arrays = telemetry.unpack()
    health = stream_health(arrays)
    failures = []

    print("\nsamples            : {}".format(health["samples"]))
    print("measured rate      : {:.1f} Hz".format(health["measured_rate_hz"]))
    print("largest gap        : {:.4f} s".format(health["maximum_gap_s"]))
    print("peak |tau|/limit   : {:.3f}".format(health["maximum_torque_utilisation"]))
    print("rate-saturated     : {:.3%}".format(health["rate_saturated_fraction"]))
    print("limit-saturated    : {:.3%}".format(health["limit_saturated_fraction"]))

    if health["measured_rate_hz"] < arguments.minimum_rate_hz:
        failures.append(
            "rate {:.1f} Hz is below the required {:.1f} Hz".format(
                health["measured_rate_hz"], arguments.minimum_rate_hz
            )
        )

    residual = float(
        np.max(
            np.abs(
                arrays["torque_tau_d_unsaturated"]
                - arrays["torque_tau_task"]
                - arrays["torque_tau_bias"]
            )
        )
    )
    print("decomposition resid: {:.3e} Nm".format(residual))
    if residual > 1e-6:
        failures.append(
            "tau_task + tau_bias does not reproduce tau_d_unsaturated "
            "({:.3e} Nm); the message layout is wrong".format(residual)
        )

    jacobian = arrays["torque_jacobian"]
    print("jacobian shape     : {}".format(jacobian.shape))
    ranks = np.linalg.matrix_rank(jacobian)
    print("jacobian rank      : min {} max {}".format(int(ranks.min()), int(ranks.max())))
    if jacobian.shape[1:] != (6, 7):
        failures.append("jacobian is not 6x7; check the column-major unpacking")
    elif ranks.min() < 5:
        failures.append(
            "jacobian rank dropped to {}; the arm is at or near a singularity, "
            "or the unpacking is wrong".format(int(ranks.min()))
        )

    limits = np.asarray(telemetry.tau_limit, dtype=float)
    print("tau limits [Nm]    : {}".format(limits.tolist()))
    if limits.shape != (7,) or np.any(limits <= 0.0):
        failures.append("torque limits are not seven positive values")

    if failures:
        print("\nFAIL:")
        for failure in failures:
            print("  - {}".format(failure))
        raise SystemExit(1)
    print("\nPASS: torque telemetry is ready for collection.")


if __name__ == "__main__":
    main()
