#!/usr/bin/env python3
"""Collect or import uniquely identified hardware demonstrations.

`record` is the ROS/Panda adapter.  It saves/queues accepted data locally and
immediately returns the robot toward the common start pose; it never runs GP
training or SSH in the recorder process.  Run ``dispatch_queue.py`` separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hardware.pipeline import ExperimentStore, ModelConfig, load_json


def configuration(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(
        seed=args.seed,
        optimizer_restarts=args.optimizer_restarts,
    )


def raw_from_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def demo_id(index: int) -> str:
    return "demo_{:04d}".format(index)


def initialize_store(args: argparse.Namespace) -> ExperimentStore:
    store = ExperimentStore(args.session)
    if not (store.root / "session.json").exists():
        store.initialize(
            {
                "experiment_id": args.experiment_id,
                "operator_id": args.operator_id,
                "target_demos": args.count,
                "task": args.task,
                "model_config": configuration(args).__dict__,
            }
        )
    return store


def import_demo(args: argparse.Namespace) -> None:
    store = initialize_store(args)
    arrays = raw_from_npz(args.input)
    index = args.start_index
    store.commit_demo(
        demo_id(index),
        arrays,
        {
            "experiment_id": args.experiment_id,
            "operator_id": args.operator_id,
            "task": args.task,
            "source": str(args.input.resolve()),
        },
        configuration(args),
        require_torque=getattr(args, "require_torque", False),
    )
    print("queued", demo_id(index))


def record_ros(args: argparse.Namespace) -> None:
    try:
        import rospy
        from geometry_msgs.msg import PoseStamped
        from ILoSA.ILoSA import ILoSA
    except ImportError as error:
        raise SystemExit(
            "ROS/Panda dependencies are unavailable. Run this command from the "
            "sourced ROS1 ILoSA workspace: {}".format(error)
        )

    store = initialize_store(args)
    rospy.init_node("safeilosa_collect_demos", anonymous=True)
    robot = ILoSA()
    robot.connect_ROS(use_dynamic_reconfigure=True, record_torque=not args.no_torque)
    rospy.sleep(args.connect_wait_s)
    if not args.no_torque:
        # Fail here, before the operator records fifty demonstrations, rather
        # than discovering at analysis time that the session is kinematics
        # only -- which is exactly how the previous session lost its torque
        # data.
        robot.connect_torque_telemetry(timeout_s=args.torque_wait_s, required=True)
        print(
            "torque telemetry live on {}".format(robot.torque_telemetry.topic)
        )
    common_start = None
    accepted = 0
    index = args.start_index
    while accepted < args.count and not rospy.is_shutdown():
        identifier = demo_id(index)
        print("\n{}: move to the start, then begin kinesthetic recording.".format(identifier))
        robot.Kinesthetic_Demonstration()
        answer = input("Keep {}? [y/N] ".format(identifier)).strip().lower()
        if not answer.startswith("y"):
            print("discarded {}; repeat the same demo ID".format(identifier))
            continue
        arrays = {
            "time_monotonic_s": np.asarray(robot.recorded_time_monotonic),
            "time_ros_s": np.asarray(robot.recorded_time_ros),
            "position_m": np.asarray(robot.recorded_traj),
            "orientation_wxyz": np.asarray(robot.recorded_ori),
            "joint_position_rad": np.asarray(robot.recorded_joint),
            "gripper_width_m": np.asarray(robot.recorded_gripper),
        }
        arrays.update(robot.recorded_torque)
        store.commit_demo(
            identifier,
            arrays,
            {
                "experiment_id": args.experiment_id,
                "operator_id": args.operator_id,
                "task": args.task,
                "source": "ros_kinesthetic_recording",
            },
            configuration(args),
            require_torque=not args.no_torque,
        )
        torque_qc = load_json(store.demo_dir(identifier) / "qc_raw.json")["torque"]
        if torque_qc.get("present"):
            print(
                "accepted and queued {} ({} torque samples at {:.0f} Hz, "
                "peak utilisation {:.2f})".format(
                    identifier,
                    torque_qc["samples"],
                    torque_qc["measured_rate_hz"],
                    torque_qc["maximum_torque_utilisation"],
                )
            )
        else:
            print("accepted and queued", identifier)
        accepted += 1
        index += 1
        if common_start is None:
            common_start = arrays["position_m"][0], arrays["orientation_wxyz"][0]
        if args.auto_return and common_start is not None:
            position, orientation = common_start
            target = PoseStamped()
            target.pose.position.x, target.pose.position.y, target.pose.position.z = position
            target.pose.orientation.w = orientation[0]
            target.pose.orientation.x = orientation[1]
            target.pose.orientation.y = orientation[2]
            target.pose.orientation.z = orientation[3]
            print("returning robot to common start; verify it before the next demo")
            robot.go_to_pose(target)


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--operator-id", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--optimizer-restarts", type=int, default=20)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    imported = subparsers.add_parser("import", help="commit an existing raw NPZ")
    add_common(imported)
    imported.add_argument("--input", type=Path, required=True)
    imported.add_argument(
        "--require-torque",
        action="store_true",
        help="reject an archive that carries no torque telemetry",
    )
    imported.set_defaults(function=import_demo)
    record = subparsers.add_parser("record", help="record from the Panda through ROS")
    add_common(record)
    record.add_argument("--connect-wait-s", type=float, default=2.0)
    record.add_argument("--auto-return", action="store_true")
    record.add_argument(
        "--no-torque",
        action="store_true",
        help=(
            "record kinematics only. Produces a session that cannot support "
            "the actuator-feasibility results; use only for a rig without the "
            "rebuilt controller."
        ),
    )
    record.add_argument(
        "--torque-wait-s",
        type=float,
        default=5.0,
        help="how long to wait for the first /certified_torque_state message",
    )
    record.set_defaults(function=record_ros)
    args = parser.parse_args()
    if args.count < 1 or args.start_index < 1:
        parser.error("--count and --start-index must be positive")
    args.function(args)


if __name__ == "__main__":
    main()
