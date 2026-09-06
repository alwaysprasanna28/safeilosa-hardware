#!/usr/bin/env python3
"""Non-robot smoke test for the hardware data-collection pipeline.

This script never imports ROS and never sends robot commands. It checks that
synthetic demonstrations can be committed atomically, queued, converted to the
same training representation used by ILoSA, fitted as GP model bundles, and
updated from an identical correction transaction for ILoSA and Safe-ILoSA.

An optional SSH readiness check verifies that the future worker server is
reachable and has compatible Python, NumPy, SciPy, and scikit-learn imports.
It does not upload data or start a persistent remote worker.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.gaussian_process.kernels import ConstantKernel as C
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ILoSA.gaussian_process import InteractiveGP  # noqa: E402


SCHEMA_VERSION = 1


def resample(recorded_traj: np.ndarray, step: int) -> np.ndarray:
    """Exact NumPy equivalent of ``ILoSA.data_prep.resample`` without ROS."""
    resampled_delta = np.subtract(
        recorded_traj[step:, :], recorded_traj[:-step, :]
    )
    for index in range(step):
        terminal_delta = np.subtract(
            recorded_traj[-1, :].reshape(1, 3),
            recorded_traj[-step + index, :].reshape(1, 3),
        )
        resampled_delta = np.concatenate(
            (resampled_delta, terminal_delta), axis=0
        )
    return resampled_delta


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def synthetic_demo(index: int, samples: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(10_000 + index)
    time_s = np.arange(samples, dtype=float) / 10.0
    phase = np.linspace(0.0, 1.0, samples)
    position = np.column_stack(
        (
            0.42 + 0.10 * phase,
            0.02 * np.sin(np.pi * phase),
            0.30 - 0.04 * phase,
        )
    )
    position += rng.normal(0.0, 1e-4, size=position.shape)
    orientation = np.zeros((samples, 4), dtype=float)
    orientation[:, 0] = 1.0
    joints = np.tile(np.linspace(-0.2, 0.2, 7), (samples, 1))
    joints += rng.normal(0.0, 1e-4, size=joints.shape)
    return {
        "time_monotonic_s": time_s,
        "time_ros_s": 1_700_000_000.0 + time_s,
        "position_m": position,
        "orientation_wxyz": orientation,
        "joint_position_rad": joints,
        "gripper_width_m": np.full((samples, 1), 0.08),
    }


def validate_raw(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    required = {
        "time_monotonic_s",
        "time_ros_s",
        "position_m",
        "orientation_wxyz",
        "joint_position_rad",
        "gripper_width_m",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError("missing raw fields: {}".format(", ".join(missing)))
    count = len(arrays["time_monotonic_s"])
    if count < 8:
        raise ValueError("demonstration has fewer than eight samples")
    if any(len(arrays[key]) != count for key in required):
        raise ValueError("raw fields have inconsistent sample counts")
    if any(not np.all(np.isfinite(arrays[key])) for key in required):
        raise ValueError("raw fields contain non-finite values")
    dt = np.diff(arrays["time_monotonic_s"])
    if np.any(dt <= 0.0):
        raise ValueError("timestamps are not strictly increasing")
    quaternion_norm = np.linalg.norm(arrays["orientation_wxyz"], axis=1)
    if np.max(np.abs(quaternion_norm - 1.0)) > 1e-3:
        raise ValueError("quaternion norm is outside tolerance")
    return {
        "accepted": True,
        "samples": count,
        "measured_rate_hz": float(1.0 / np.mean(dt)),
        "maximum_gap_s": float(np.max(dt)),
    }


def make_gp_bundle(raw_path: Path, seed: int) -> dict[str, Any]:
    with np.load(raw_path, allow_pickle=False) as archive:
        raw = {key: archive[key] for key in archive.files}
    qc = validate_raw(raw)
    trajectory = raw["position_m"]
    delta = resample(trajectory, step=2)
    d_k = np.zeros_like(trajectory)

    np.random.seed(seed)
    kernel = (
        C(constant_value=0.01, constant_value_bounds=[0.0005, 0.04])
        * RBF(
            length_scale=[0.1, 0.1, 0.1],
            length_scale_bounds=[0.025, 0.2],
        )
        + WhiteKernel(0.00025, [0.0001, 0.0005])
    )
    # The smoke test uses zero restarts so it finishes quickly. The hardware
    # protocol retains the preregistered production value (currently 20).
    delta_gp = InteractiveGP(
        X=trajectory,
        Y=delta,
        y_lim=[-0.04, 0.04],
        kernel=kernel,
        n_restarts_optimizer=0,
    )
    delta_gp.fit()
    stiffness_gp = InteractiveGP(
        X=trajectory,
        Y=d_k,
        y_lim=[0.0, 2000.0],
        kernel=delta_gp.kernel_,
        optimizer=None,
    )
    stiffness_gp.fit()
    # InteractiveGP.predict currently supports one query point per call.
    predicted_rows = []
    sigma_rows = []
    for point in trajectory:
        prediction, sigma, _ = delta_gp.predict(point.reshape(1, -1))
        predicted_rows.append(prediction[0])
        sigma_rows.append(float(np.asarray(sigma).item()))
    if not np.all(np.isfinite(predicted_rows)) or not np.all(
        np.isfinite(sigma_rows)
    ):
        raise ValueError("GP validation produced non-finite values")
    return {
        "schema_version": SCHEMA_VERSION,
        "raw_demo_sha256": sha256(raw_path),
        "random_seed": seed,
        "Delta": delta_gp,
        "Stiffness": stiffness_gp,
        "training_orientation_wxyz": raw["orientation_wxyz"],
        "training_gripper_width_m": raw["gripper_width_m"],
        "raw_qc": qc,
    }


def apply_identical_correction(
    bundle: dict[str, Any], demo_index: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    updated = copy.deepcopy(bundle)
    delta_gp = updated["Delta"]
    stiffness_gp = updated["Stiffness"]
    sample_index = len(delta_gp.X) // 2
    x = delta_gp.X[sample_index].reshape(1, -1)
    delta_mu, _, _ = delta_gp.predict(x)
    stiffness_mu, _, _ = stiffness_gp.predict(x, return_std=False)
    uncertain = bool(np.asarray(delta_gp.is_uncertain(theta=0.4)).item())
    delta_increment = np.array([0.001, 0.0, 0.0])
    stiffness_increment = np.array([5.0, 0.0, 0.0])
    delta_gp.update_with_k(
        x=x,
        mu=delta_mu[0],
        epsilon_mu=delta_increment,
        is_uncertain=uncertain,
    )
    stiffness_gp.update_with_k(
        x=x,
        mu=stiffness_mu[0],
        epsilon_mu=stiffness_increment,
        is_uncertain=uncertain,
    )
    transaction = {
        "demo_index": demo_index,
        "sample_index": sample_index,
        "x_m": x[0].tolist(),
        "delta_increment_m": delta_increment.tolist(),
        "stiffness_increment_n_per_m": stiffness_increment.tolist(),
        "is_uncertain": uncertain,
    }
    return updated, transaction


def assert_intent_equal(left: dict[str, Any], right: dict[str, Any]) -> None:
    for name in ("Delta", "Stiffness"):
        for field in ("X", "Y", "K_inv"):
            if not np.array_equal(getattr(left[name], field), getattr(right[name], field)):
                raise AssertionError("paired intent differs at {}.{}".format(name, field))


def ssh_readiness(target: str) -> dict[str, Any]:
    probe = (
        "import json,platform; "
        "import numpy,scipy,sklearn; "
        "print(json.dumps({'python':platform.python_version(),"
        "'numpy':numpy.__version__,'scipy':scipy.__version__,"
        "'sklearn':sklearn.__version__},sort_keys=True))"
    )
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        target,
        "python3",
        "-c",
        probe,
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def run_trial(args: argparse.Namespace) -> Path:
    workspace = args.workspace.resolve()
    if workspace.exists():
        if not args.replace:
            raise SystemExit(
                "workspace exists; choose a new --workspace or pass --replace: {}".format(
                    workspace
                )
            )
        if workspace == ROOT or ROOT in workspace.parents:
            raise SystemExit("refusing to replace a repository path")
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    queue_dir = workspace / "queue"
    queue_dir.mkdir()

    manifest_rows: list[dict[str, Any]] = []
    started = time.monotonic()
    for demo_index in range(1, args.demos + 1):
        demo_id = "demo_{:04d}".format(demo_index)
        demo_dir = workspace / demo_id
        raw_path = demo_dir / "raw_demo.npz"
        arrays = synthetic_demo(demo_index, args.samples)
        qc = validate_raw(arrays)
        atomic_npz(raw_path, **arrays)
        atomic_json(demo_dir / "qc_raw.json", qc)
        atomic_json(
            demo_dir / "metadata.json",
            {
                "schema_version": SCHEMA_VERSION,
                "demo_id": demo_id,
                "condition": "synthetic_pipeline_check",
                "raw_demo_sha256": sha256(raw_path),
            },
        )
        job_path = queue_dir / (demo_id + ".json")
        atomic_json(job_path, {"demo_id": demo_id, "status": "RAW"})

        job = {"demo_id": demo_id, "status": "TRAINING"}
        atomic_json(job_path, job)
        bundle = make_gp_bundle(raw_path, seed=args.seed + demo_index)
        baseline_path = demo_dir / "models" / "baseline_bundle.pkl"
        atomic_pickle(baseline_path, bundle)
        with baseline_path.open("rb") as stream:
            baseline = pickle.load(stream)
        if baseline["raw_demo_sha256"] != sha256(raw_path):
            raise AssertionError("baseline bundle is tied to the wrong raw demo")
        atomic_json(
            demo_dir / "qc_model.json",
            {
                "accepted": True,
                "baseline_bundle_sha256": sha256(baseline_path),
                "raw_demo_sha256": baseline["raw_demo_sha256"],
            },
        )
        (demo_dir / "READY").touch(exist_ok=False)
        atomic_json(job_path, {"demo_id": demo_id, "status": "READY"})

        # A single correction transaction is the source of truth. It is
        # applied independently to two baseline copies and equality is checked.
        ilosa_updated, transaction = apply_identical_correction(
            copy.deepcopy(baseline), demo_index
        )
        safeilosa_updated, transaction_safe = apply_identical_correction(
            copy.deepcopy(baseline), demo_index
        )
        if transaction != transaction_safe:
            raise AssertionError("paired correction transactions differ")
        assert_intent_equal(ilosa_updated, safeilosa_updated)
        interactive_dir = demo_dir / "interactive"
        atomic_json(interactive_dir / "correction_transaction.json", transaction)
        atomic_pickle(interactive_dir / "ilosa_updated_bundle.pkl", ilosa_updated)
        atomic_pickle(
            interactive_dir / "safeilosa_updated_bundle.pkl", safeilosa_updated
        )
        atomic_json(job_path, {"demo_id": demo_id, "status": "COMPLETE"})
        manifest_rows.append(
            {
                "demo_id": demo_id,
                "status": "COMPLETE",
                "raw_demo_sha256": sha256(raw_path),
                "baseline_bundle_sha256": sha256(baseline_path),
                "correction_transactions": 1,
                "paired_intent_equal": True,
            }
        )

    manifest_path = workspace / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)

    remote = None
    if args.ssh_target:
        remote = ssh_readiness(args.ssh_target)
    summary = {
        "passed": True,
        "schema_version": SCHEMA_VERSION,
        "demos_completed": args.demos,
        "elapsed_s": time.monotonic() - started,
        "workspace": str(workspace),
        "ssh_target": args.ssh_target or "",
        "remote_versions": remote,
    }
    atomic_json(workspace / "trial_summary.json", summary)
    return workspace / "trial_summary.json"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--workspace",
        type=Path,
        default=Path("/tmp/safeilosa_hardware_pipeline_trial"),
    )
    result.add_argument("--demos", type=int, default=3)
    result.add_argument("--samples", type=int, default=20)
    result.add_argument("--seed", type=int, default=7)
    result.add_argument(
        "--ssh-target",
        help="optional user@host for dependency/connectivity readiness only",
    )
    result.add_argument(
        "--replace",
        action="store_true",
        help="replace the exact trial workspace after repository-safety checks",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    if args.demos < 1:
        raise SystemExit("--demos must be at least 1")
    if args.samples < 8:
        raise SystemExit("--samples must be at least 8")
    summary_path = run_trial(args)
    print("PASS: hardware pipeline smoke test")
    print(summary_path)


if __name__ == "__main__":
    main()
