#!/usr/bin/env python3
"""Rebuild queued interactive corrections locally or on the GP worker server."""

from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hardware.pipeline import (  # noqa: E402
    ExperimentStore,
    assert_intent_equal,
    atomic_json,
    atomic_pickle,
    sha256,
)


WORKER = ROOT / "experiments" / "hardware" / "remote_worker.py"


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True)


def load_bundle(path: Path) -> dict:
    with path.open("rb") as stream:
        return pickle.load(stream)


def finalize(store: ExperimentStore, demo_id: str, shared_path: Path) -> None:
    demo_dir = store.demo_dir(demo_id)
    live_path = demo_dir / "interactive" / "live_ilosa_updated_bundle.pkl"
    shared = load_bundle(shared_path)
    if live_path.exists():
        assert_intent_equal(load_bundle(live_path), shared)
    interactive = demo_dir / "interactive"
    ilosa_path = interactive / "ilosa_updated_bundle.pkl"
    safe_path = interactive / "safeilosa_updated_bundle.pkl"
    atomic_pickle(ilosa_path, shared)
    atomic_pickle(safe_path, shared)
    assert_intent_equal(load_bundle(ilosa_path), load_bundle(safe_path))
    atomic_json(
        interactive / "paired_rebuild.json",
        {
            "status": "COMPLETE",
            "shared_bundle_sha256": sha256(shared_path),
            "ilosa_bundle_sha256": sha256(ilosa_path),
            "safeilosa_bundle_sha256": sha256(safe_path),
            "paired_intent_equal": True,
        },
    )
    store.transition(demo_id, "COMPLETE", shared_bundle_sha256=sha256(shared_path))


def local_dispatch(store: ExperimentStore, demo_id: str) -> None:
    demo_dir = store.demo_dir(demo_id)
    transactions = demo_dir / "interactive" / "transactions.jsonl"
    run([
        sys.executable, str(WORKER), "rebuild", "--job-dir", str(demo_dir),
        "--transactions", str(transactions),
    ])
    finalize(store, demo_id, demo_dir / "interactive" / "shared_updated_bundle.pkl")


def remote_dispatch(
    store: ExperimentStore,
    demo_id: str,
    target: str,
    remote_root: str,
    remote_worker: str,
    remote_python: str,
) -> None:
    demo_dir = store.demo_dir(demo_id)
    remote_dir = remote_root.rstrip("/") + "/" + demo_id
    transactions = demo_dir / "interactive" / "transactions.jsonl"
    try:
        run(["ssh", "-o", "BatchMode=yes", target, "mkdir", "-p", remote_dir + "/interactive"])
        run(["scp", "-q", str(transactions), target + ":" + remote_dir + "/interactive/"])
        run([
            "ssh", "-o", "BatchMode=yes", target, remote_python, remote_worker,
            "rebuild", "--job-dir", remote_dir, "--transactions",
            remote_dir + "/interactive/transactions.jsonl",
        ])
        local_shared = demo_dir / "interactive" / "shared_updated_bundle.pkl"
        run([
            "scp", "-q",
            target + ":" + remote_dir + "/interactive/shared_updated_bundle.pkl",
            str(local_shared),
        ])
        finalize(store, demo_id, local_shared)
    except Exception as error:
        store.transition(demo_id, "FAILED", failure_reason=str(error))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local-worker", action="store_true")
    mode.add_argument("--ssh-target")
    parser.add_argument("--remote-root")
    parser.add_argument("--remote-worker")
    parser.add_argument("--remote-python", default="python3")
    args = parser.parse_args()
    if args.ssh_target and (not args.remote_root or not args.remote_worker):
        parser.error("SSH mode needs --remote-root and --remote-worker")
    store = ExperimentStore(args.session)
    for job in store.jobs(["CORRECTION_PENDING"]):
        if args.local_worker:
            local_dispatch(store, job["demo_id"])
        else:
            remote_dispatch(
                store, job["demo_id"], args.ssh_target, args.remote_root,
                args.remote_worker, args.remote_python,
            )
        print(store.read_job(job["demo_id"]), flush=True)


if __name__ == "__main__":
    main()
