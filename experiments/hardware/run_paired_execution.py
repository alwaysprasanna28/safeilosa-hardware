#!/usr/bin/env python3
"""Experiment 1 runner: execute one trial, or a whole session, on the robot.

Each trial runs one execution layer over one demonstration's recorded
correction stream.  Nothing about the learning changes between arms -- only how
the learned impedance is executed -- so this measures the paper's stated
contribution directly, with the loop closed.

Typical session:

    # once, before touching the robot
    rosrun safeilosa_hardware_experiments check_torque_stream --minimum-rate-hz 900

    # build the randomised, counterbalanced trial order
    rosrun safeilosa_hardware_experiments run_paired_execution plan \\
        --session /abs/path/hardware_runs/2026-09-10_box_pushing \\
        --experiment-root /abs/path/experiment1/box_pushing --seed 20260910

    # run trials one at a time; the operator scores each blind
    rosrun safeilosa_hardware_experiments run_paired_execution run \\
        --experiment-root /abs/path/experiment1/box_pushing

Safety: the arm moves. Verify the fixture, the workspace and the e-stop before
every trial. Escape aborts the control loop; the hardware e-stop is the real
stop. The runner refuses to move until the operator confirms per trial unless
``--no-confirm`` is passed.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hardware.paired_execution import (  # noqa: E402
    BLIND_LABELS,
    Trial,
    build_manifest,
    intent_fingerprint,
    load_transactions,
    make_step_hook,
    read_manifest,
    transaction_schedule,
    update_trial,
    verify_intent_equality,
    write_manifest,
)
from experiments.hardware.pipeline import (  # noqa: E402
    ExperimentStore,
    atomic_json,
    atomic_npz,
    now_iso,
    sha256,
    validate_torque,
)

MANIFEST_NAME = "manifest.json"


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------


def plan(args: argparse.Namespace) -> None:
    store = ExperimentStore(args.session)
    demo_ids = sorted(
        path.name
        for path in args.session.iterdir()
        if path.is_dir()
        and (path / "models" / "baseline_bundle.pkl").exists()
        and (path / "interactive" / "transactions.jsonl").exists()
    )
    if args.limit:
        demo_ids = demo_ids[: args.limit]
    if not demo_ids:
        raise SystemExit(
            "no demonstration in {} has both a baseline bundle and a recorded "
            "correction stream".format(args.session)
        )
    trials = build_manifest(demo_ids, args.seed)
    args.experiment_root.mkdir(parents=True, exist_ok=True)
    write_manifest(
        args.experiment_root / MANIFEST_NAME,
        trials,
        {
            "session": str(args.session.resolve()),
            "seed": args.seed,
            "control_rate_hz": args.control_rate_hz,
            "duration_scale": args.duration_scale,
            "gamma": args.gamma,
            "alpha": args.alpha,
            "demonstrations": len(demo_ids),
            # Frozen up front so the analysis cannot be steered after seeing
            # the data.
            "primary_outcome": args.primary_outcome,
            "analysis": "paired per-demo differences, two-sided Wilcoxon signed-rank",
        },
    )
    print(
        "planned {} trials over {} demonstrations (seed {})".format(
            len(trials), len(demo_ids), args.seed
        )
    )
    print("manifest:", args.experiment_root / MANIFEST_NAME)


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------


def _load_bundle(demo_dir: Path) -> dict:
    with (demo_dir / "models" / "baseline_bundle.pkl").open("rb") as stream:
        return pickle.load(stream)


def _prepare_robot(robot, bundle: dict) -> None:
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


def _total_steps(demo_dir: Path, control_rate_hz: float, scale: float) -> int:
    with np.load(demo_dir / "raw_demo.npz", allow_pickle=False) as archive:
        stamps = archive["time_monotonic_s"]
    duration = float(stamps[-1] - stamps[0])
    return max(1, int(round(duration * scale * control_rate_hz)))


def _score_outcome(trial: Trial, args: argparse.Namespace) -> dict:
    """Blind per-trial scoring.

    The operator is shown the blind label, never the arm, so the success
    judgement cannot be biased by knowing which layer ran.
    """
    if args.no_score:
        return {"scored": False}
    print("\n--- score {} (do not guess which system this was) ---".format(trial.blind_label))
    success = input("task succeeded? [y/N] ").strip().lower().startswith("y")
    error_text = input("goal error [m] (blank if not measured): ").strip()
    notes = input("notes (blank for none): ").strip()
    outcome = {"scored": True, "success": success, "notes": notes}
    if error_text:
        try:
            outcome["goal_error_m"] = float(error_text)
        except ValueError:
            print("could not parse goal error; recorded as text")
            outcome["goal_error_text"] = error_text
    return outcome


def run(args: argparse.Namespace) -> None:
    manifest_path = args.experiment_root / MANIFEST_NAME
    trials, metadata = read_manifest(manifest_path)
    session = Path(metadata["session"])

    pending = [t for t in trials if t.status == "PENDING"]
    if args.trial_index is not None:
        pending = [t for t in trials if t.trial_index == args.trial_index]
        if not pending:
            raise SystemExit("trial {} not found".format(args.trial_index))
    if not pending:
        print("all trials complete")
        return
    if args.max_trials:
        pending = pending[: args.max_trials]

    try:
        import rospy
        import sklearn  # noqa: F401
        from ILoSA.ILoSA import ILoSA
        from ILoSA.safe_execution import (
            CertifiedExecution,
            ImpedanceCommandPublisher,
            UncertifiedExecution,
            history_arrays,
        )
    except ImportError as error:
        raise SystemExit("run from the sourced ROS1 ILoSA workspace: {}".format(error))

    from experiments.safeilosa_core import SafeILoSAConfig

    rospy.init_node("safeilosa_paired_execution", anonymous=True)
    robot = ILoSA()
    robot.connect_ROS(use_dynamic_reconfigure=True, record_torque=True)
    rospy.sleep(args.connect_wait_s)
    robot.connect_torque_telemetry(timeout_s=args.torque_wait_s, required=True)
    publisher = ImpedanceCommandPublisher()
    print("torque telemetry live; impedance commands on", publisher.topic)

    for trial in pending:
        demo_dir = session / trial.demo_id
        print(
            "\n=== trial {}/{}: {} [{}] ===".format(
                trial.trial_index + 1, len(trials), trial.demo_id, trial.blind_label
            )
        )
        if not args.no_confirm:
            answer = input("fixture reset and workspace clear? [y/N/q] ").strip().lower()
            if answer.startswith("q"):
                print("stopping; remaining trials stay PENDING")
                return
            if not answer.startswith("y"):
                print("skipped")
                continue

        bundle = _load_bundle(demo_dir)
        _prepare_robot(robot, bundle)
        transactions = load_transactions(demo_dir)
        steps = _total_steps(demo_dir, metadata["control_rate_hz"], metadata["duration_scale"])
        schedule = transaction_schedule(transactions, steps)

        if trial.arm == "safeilosa":
            config = SafeILoSAConfig(
                dt=1.0 / metadata["control_rate_hz"],
                alpha=metadata["alpha"],
                gamma=metadata["gamma"],
            )
            initial = np.clip(
                np.asarray(robot.Stiffness.predict(
                    robot.Delta.X[0].reshape(1, 3), return_std=False)[0][0]
                ) + robot.K_mean, robot.K_min, robot.K_max)
            layer = CertifiedExecution(
                publisher, robot.torque_telemetry, config, initial,
                control_steps=steps,
            )
        else:
            layer = UncertifiedExecution(publisher)
        robot.execution_layer = layer

        applied: list[int] = []
        robot.go_to_start()
        executed_steps = robot.Replay_Control(
            steps, on_step=make_step_hook(robot, schedule, applied)
        )
        robot.execution_layer = None

        fingerprint = intent_fingerprint(robot.Delta, robot.Stiffness)
        torque = getattr(robot, "execution_torque", {}) or {}
        trial_dir = args.experiment_root / "trials" / "trial_{:04d}".format(trial.trial_index)
        arrays = dict(torque)
        arrays.update(history_arrays(layer))
        if arrays:
            atomic_npz(trial_dir / "execution.npz", **arrays)

        complete = len(applied) == len(transactions) and executed_steps == steps
        record = {
            "trial_index": trial.trial_index,
            "demo_id": trial.demo_id,
            "arm": trial.arm,
            "blind_label": trial.blind_label,
            "order_in_pair": trial.order_in_pair,
            "ended_at": now_iso(),
            "requested_steps": steps,
            "executed_steps": executed_steps,
            "transactions_total": len(transactions),
            "transactions_applied": len(applied),
            "complete": complete,
            "intent_fingerprint": fingerprint,
            "baseline_bundle_sha256": sha256(demo_dir / "models" / "baseline_bundle.pkl"),
            "torque_qc": validate_torque(torque) if torque else {"present": False},
        }
        if isinstance(layer, CertifiedExecution):
            record["steps_without_telemetry"] = layer.steps_without_telemetry
        atomic_json(trial_dir / "trial.json", record)

        if not complete:
            print(
                "WARNING: trial incomplete ({} / {} steps, {} / {} corrections). "
                "Mark it void and repeat it.".format(
                    executed_steps, steps, len(applied), len(transactions)
                )
            )
        trial.outcome = _score_outcome(trial, args)
        trial.outcome.update(
            {k: record[k] for k in ("complete", "executed_steps", "transactions_applied")}
        )
        trial.status = "COMPLETE" if complete else "VOID"
        update_trial(manifest_path, trial)
        print("recorded", trial_dir)

    _report_pairing(args.experiment_root, manifest_path)


def _report_pairing(experiment_root: Path, manifest_path: Path) -> None:
    """Check that both arms of each completed pair saw identical intent."""
    trials, _ = read_manifest(manifest_path)
    by_demo: dict[str, dict[str, dict]] = {}
    for trial in trials:
        record_path = (
            experiment_root / "trials" / "trial_{:04d}".format(trial.trial_index) / "trial.json"
        )
        if trial.status != "COMPLETE" or not record_path.exists():
            continue
        by_demo.setdefault(trial.demo_id, {})[trial.arm] = json.loads(
            record_path.read_text()
        )
    matched, mismatched = 0, []
    for demo_id, arms in by_demo.items():
        if len(arms) != 2:
            continue
        if verify_intent_equality(
            arms["ilosa"]["intent_fingerprint"], arms["safeilosa"]["intent_fingerprint"]
        ):
            matched += 1
        else:
            mismatched.append(demo_id)
    print("\ncomplete pairs with verified identical intent: {}".format(matched))
    if mismatched:
        print("INTENT MISMATCH in {} pairs: {}".format(len(mismatched), mismatched))
        print("Those pairs are not valid comparisons and must be repeated.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    planner = subparsers.add_parser("plan", help="build the randomised trial order")
    planner.add_argument("--session", type=Path, required=True)
    planner.add_argument("--experiment-root", type=Path, required=True)
    planner.add_argument("--seed", type=int, required=True,
                         help="record this in the pre-registration")
    planner.add_argument("--control-rate-hz", type=float, default=100.0)
    planner.add_argument("--duration-scale", type=float, default=1.5,
                         help="trial length as a multiple of the demonstration duration")
    planner.add_argument("--gamma", type=float, default=1.5)
    planner.add_argument("--alpha", type=float, default=6.0)
    planner.add_argument("--limit", type=int, default=0)
    planner.add_argument("--primary-outcome", default="peak_torque_utilisation")
    planner.set_defaults(function=plan)

    runner = subparsers.add_parser("run", help="execute pending trials")
    runner.add_argument("--experiment-root", type=Path, required=True)
    runner.add_argument("--trial-index", type=int, default=None)
    runner.add_argument("--max-trials", type=int, default=0)
    runner.add_argument("--connect-wait-s", type=float, default=2.0)
    runner.add_argument("--torque-wait-s", type=float, default=5.0)
    runner.add_argument("--no-confirm", action="store_true",
                        help="do not ask before each trial (only for a caged cell)")
    runner.add_argument("--no-score", action="store_true",
                        help="skip blind outcome scoring")
    runner.set_defaults(function=run)

    arguments = parser.parse_args()
    arguments.function(arguments)


if __name__ == "__main__":
    main()
