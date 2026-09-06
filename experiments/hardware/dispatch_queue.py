#!/usr/bin/env python3
"""Dispatch pending demonstration jobs to a local or SSH GP worker.

The local mode is the commissioning mode. SSH mode requires a pre-provisioned
server containing this repository (or an equivalent worker checkout) and uses
only immutable job directories plus hash checks.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hardware.pipeline import ExperimentStore, load_json, sha256


WORKER = ROOT / "experiments" / "hardware" / "remote_worker.py"


def local_dispatch(store: ExperimentStore, demo_id: str) -> None:
    store.transition(demo_id, "TRAINING")
    completed = subprocess.run(
        [sys.executable, str(WORKER), "train", "--job-dir", str(store.demo_dir(demo_id))],
        text=True,
        capture_output=True,
    )
    if completed.returncode:
        store.transition(
            demo_id,
            "FAILED",
            worker_stderr=completed.stderr[-4000:],
            worker_stdout=completed.stdout[-4000:],
        )
        return
    result = load_json(store.demo_dir(demo_id) / "result.json")
    if result.get("status") != "COMPLETE":
        store.transition(demo_id, "FAILED", worker_result=result)
        return
    bundle = store.demo_dir(demo_id) / "models" / "baseline_bundle.pkl"
    if result.get("baseline_bundle_sha256") != sha256(bundle):
        store.transition(demo_id, "FAILED", failure_reason="bundle hash mismatch")
        return
    (store.demo_dir(demo_id) / "READY").touch(exist_ok=False)
    store.transition(demo_id, "READY", baseline_bundle_sha256=sha256(bundle))


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True)


def remote_dispatch(
    store: ExperimentStore,
    demo_id: str,
    target: str,
    remote_root: str,
    remote_worker: str,
    remote_python: str,
) -> None:
    """Copy a job, train it remotely, then copy verification artifacts back."""
    local_dir = store.demo_dir(demo_id)
    remote_dir = remote_root.rstrip("/") + "/" + demo_id
    try:
        store.transition(demo_id, "UPLOADING", ssh_target=target, remote_dir=remote_dir)
        run(["ssh", "-o", "BatchMode=yes", target, "mkdir", "-p", remote_dir])
        run(["scp", "-q", str(local_dir / "raw_demo.npz"), str(local_dir / "job_request.json"), target + ":" + remote_dir + "/"])
        store.transition(demo_id, "REMOTE_QUEUED")
        store.transition(demo_id, "REMOTE_TRAINING")
        run([
            "ssh", "-o", "BatchMode=yes", target, remote_python, remote_worker,
            "train", "--job-dir", remote_dir,
        ])
        store.transition(demo_id, "REMOTE_COMPLETE")
        local_models = local_dir / "models"
        local_models.mkdir(exist_ok=True)
        run(["scp", "-q", target + ":" + remote_dir + "/models/baseline_bundle.pkl", str(local_models / "baseline_bundle.pkl")])
        run(["scp", "-q", target + ":" + remote_dir + "/qc_model.json", target + ":" + remote_dir + "/result.json", str(local_dir)])
        result = load_json(local_dir / "result.json")
        bundle = local_models / "baseline_bundle.pkl"
        if result.get("status") != "COMPLETE" or result.get("baseline_bundle_sha256") != sha256(bundle):
            raise RuntimeError("remote result or downloaded model hash mismatch")
        (local_dir / "READY").touch(exist_ok=False)
        store.transition(demo_id, "READY", baseline_bundle_sha256=sha256(bundle))
    except Exception as error:
        # Failure is persisted; the raw local demo remains available for retry.
        current = store.read_job(demo_id)
        if current["status"] != "FAILED":
            store.transition(demo_id, "FAILED", failure_reason=str(error))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local-worker", action="store_true")
    mode.add_argument("--ssh-target")
    parser.add_argument("--remote-root")
    parser.add_argument("--remote-worker")
    parser.add_argument(
        "--remote-python",
        default="python3",
        help="remote Python executable; use the pinned worker venv for production",
    )
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument(
        "--watch",
        action="store_true",
        help="keep dispatching one queued job at a time until interrupted",
    )
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.ssh_target and (not args.remote_root or not args.remote_worker):
        parser.error("SSH mode needs --remote-root and --remote-worker")
    store = ExperimentStore(args.session)
    if args.poll_seconds <= 0.0:
        parser.error("--poll-seconds must be positive")
    while True:
        pending = store.jobs(["RAW"])
        for job in pending[: args.limit]:
            if args.local_worker:
                local_dispatch(store, job["demo_id"])
            else:
                remote_dispatch(
                    store,
                    job["demo_id"],
                args.ssh_target,
                args.remote_root,
                args.remote_worker,
                args.remote_python,
            )
            print(store.read_job(job["demo_id"]), flush=True)
        if not args.watch:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
