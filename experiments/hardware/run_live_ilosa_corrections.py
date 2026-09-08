#!/usr/bin/env python3
"""Run live ILoSA correction for one READY demo and persist exact updates.

This command must run only in the sourced ROS1/libfranka workspace after the
operator has verified the task fixture, robot safety limits, and start pose.
It performs no SSH or disk work in the control-loop callback.  On exit, it
creates an append-only transaction log that the server worker can rebuild for
the paired Safe-ILoSA execution.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hardware.pipeline import (  # noqa: E402
    ExperimentStore,
    atomic_json,
    atomic_npz,
    atomic_pickle,
    now_iso,
    sha256,
    validate_torque,
)


def append_transactions(path: Path, transactions: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for transaction in transactions:
            stream.write(json.dumps(transaction, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--demo-id", required=True)
    parser.add_argument("--connect-wait-s", type=float, default=2.0)
    parser.add_argument(
        "--skip-go-to-start",
        action="store_true",
        help="only if the robot has already been brought to the verified start pose",
    )
    parser.add_argument(
        "--no-torque",
        action="store_true",
        help=(
            "run without torque telemetry. The resulting session cannot "
            "support the torque-governor or certificate-violation results."
        ),
    )
    parser.add_argument(
        "--torque-wait-s",
        type=float,
        default=5.0,
        help="how long to wait for the first /certified_torque_state message",
    )
    args = parser.parse_args()
    try:
        import rospy
        import sklearn
        from ILoSA.ILoSA import ILoSA
    except ImportError as error:
        raise SystemExit("run from sourced ROS1 ILoSA workspace: {}".format(error))

    store = ExperimentStore(args.session)
    job = store.read_job(args.demo_id)
    if job["status"] != "READY":
        raise SystemExit("demo must be READY; current status is {}".format(job["status"]))
    demo_dir = store.demo_dir(args.demo_id)
    baseline_path = demo_dir / "models" / "baseline_bundle.pkl"
    with baseline_path.open("rb") as stream:
        bundle = pickle.load(stream)
    if bundle["raw_demo_sha256"] != job["raw_demo_sha256"]:
        raise SystemExit("baseline model does not match queued raw demo")
    trained_with = bundle.get("scikit_learn_version")
    if trained_with and trained_with != sklearn.__version__:
        raise SystemExit(
            "refusing to load a GP trained with scikit-learn {} into {}; "
            "use the pinned hardware environment".format(
                trained_with, sklearn.__version__
            )
        )

    rospy.init_node("safeilosa_live_ilosa_corrections", anonymous=True)
    robot = ILoSA()
    robot.connect_ROS(use_dynamic_reconfigure=True, record_torque=not args.no_torque)
    rospy.sleep(args.connect_wait_s)
    if not args.no_torque:
        # This pass does NOT attach CertifiedExecution: it is the ILoSA teaching
        # and data-collection run, so neither the governor nor the wrench clamp
        # acts here.  Torque telemetry is recorded so the session has the
        # actuator record that run_paired_execution.py needs, and because a
        # correction run without it cannot support any feasibility claim later.
        # (The wrench clamp is not applied on any path today; see
        # hardware code audit, finding H1, in the main research repository.)
        robot.connect_torque_telemetry(timeout_s=args.torque_wait_s, required=True)
        print("torque telemetry live on {}".format(robot.torque_telemetry.topic))
    robot.Delta = bundle["Delta"]
    robot.Stiffness = bundle["Stiffness"]
    robot.training_traj = robot.Delta.X
    robot.training_delta = robot.Delta.Y
    robot.training_dK = robot.Stiffness.Y
    robot.training_ori = bundle["training_orientation_wxyz"]
    robot.training_gripper = bundle["training_gripper_width_m"]
    robot.training_stiff_ori = robot.training_ori * 0.0
    robot.training_stiff_ori[:, 0] = 1.0
    robot.find_alpha()

    transactions: list[dict] = []

    def on_correction(transaction: dict) -> None:
        # Called from the controller loop: append only, no disk/network/prints.
        transaction["created_at"] = now_iso()
        transaction["baseline_bundle_sha256"] = sha256(baseline_path)
        transactions.append(transaction)

    robot.correction_callback = on_correction
    store.transition(args.demo_id, "INTERACTING")
    try:
        if not args.skip_go_to_start:
            robot.go_to_start()
        robot.Interactive_Control()
    finally:
        robot.correction_callback = None
        interactive_dir = demo_dir / "interactive"
        if transactions:
            append_transactions(interactive_dir / "transactions.jsonl", transactions)
        # Interactive_Control captures the whole execution window; persist it
        # next to the transactions it is time-aligned with.
        execution_torque = getattr(robot, "execution_torque", {}) or {}
        torque_qc = {"present": False}
        if execution_torque:
            atomic_npz(
                interactive_dir / "execution_torque.npz", **execution_torque
            )
            torque_qc = validate_torque(execution_torque)
            atomic_json(interactive_dir / "qc_execution_torque.json", torque_qc)
            print(
                "captured {} execution torque samples at {:.0f} Hz "
                "(rate-saturated {:.3%}, limit-saturated {:.3%})".format(
                    torque_qc["samples"],
                    torque_qc["measured_rate_hz"],
                    torque_qc["rate_saturated_fraction"],
                    torque_qc["limit_saturated_fraction"],
                )
            )
        elif not args.no_torque:
            print(
                "WARNING: no execution torque was captured; this run cannot "
                "support the torque-governor results"
            )
        updated_path = interactive_dir / "live_ilosa_updated_bundle.pkl"
        bundle["Delta"] = robot.Delta
        bundle["Stiffness"] = robot.Stiffness
        atomic_pickle(updated_path, bundle)
        atomic_json(
            interactive_dir / "live_summary.json",
            {
                "ended_at": now_iso(),
                "correction_transactions": len(transactions),
                "baseline_bundle_sha256": sha256(baseline_path),
                "live_updated_bundle_sha256": sha256(updated_path),
                "execution_torque": torque_qc,
            },
        )
        store.transition(
            args.demo_id,
            "CORRECTION_PENDING",
            correction_transactions=len(transactions),
            live_updated_bundle_sha256=sha256(updated_path),
        )
        print("saved {} correction transactions".format(len(transactions)))


if __name__ == "__main__":
    main()
