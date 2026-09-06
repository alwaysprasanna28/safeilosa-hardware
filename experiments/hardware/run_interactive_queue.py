#!/usr/bin/env python3
"""Create, apply, and verify shared ILoSA/Safe-ILoSA correction transactions.

This is deliberately an offline/replay runner.  It provides the durable model
and pairing semantics used by a future ROS interactive UI, without making
hardware motion decisions from a background process.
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

from experiments.hardware.pipeline import (
    ExperimentStore,
    apply_transaction,
    assert_intent_equal,
    atomic_json,
    atomic_pickle,
    correction_transaction,
    rebuild_from_transactions,
    sha256,
)


def load_bundle(path: Path) -> dict:
    with path.open("rb") as stream:
        return pickle.load(stream)


def read_jsonl(path: Path) -> list[dict]:
    values = []
    if not path.exists():
        return values
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                values.append(json.loads(line))
    return values


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Transactions are append-only; fsync makes the accepted update durable
    # before it is sent to the server rebuild worker.
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        import os

        os.fsync(stream.fileno())


def record_transaction(args: argparse.Namespace) -> None:
    store = ExperimentStore(args.session)
    job = store.read_job(args.demo_id)
    if job["status"] != "READY":
        raise SystemExit("demo must be READY; current status is {}".format(job["status"]))
    demo_dir = store.demo_dir(args.demo_id)
    bundle = load_bundle(demo_dir / "models" / "baseline_bundle.pkl")
    transactions_path = demo_dir / "interactive" / "transactions.jsonl"
    for previous in read_jsonl(transactions_path):
        bundle = apply_transaction(bundle, previous)
    transaction = correction_transaction(
        bundle,
        np.asarray(args.x_m),
        np.asarray(args.delta_increment_m),
        np.asarray(args.stiffness_increment_n_per_m),
        theta=args.theta,
    )
    transaction["baseline_bundle_sha256"] = sha256(
        demo_dir / "models" / "baseline_bundle.pkl"
    )
    append_jsonl(transactions_path, transaction)
    if job["status"] == "READY":
        store.transition(args.demo_id, "INTERACTING")
    print(json.dumps(transaction, indent=2, sort_keys=True))


def finish_interaction(args: argparse.Namespace) -> None:
    store = ExperimentStore(args.session)
    job = store.read_job(args.demo_id)
    if job["status"] != "INTERACTING":
        raise SystemExit("demo must be INTERACTING; current status is {}".format(job["status"]))
    transactions = read_jsonl(
        store.demo_dir(args.demo_id) / "interactive" / "transactions.jsonl"
    )
    if not transactions:
        raise SystemExit("refusing to finish an interaction without transactions")
    store.transition(args.demo_id, "CORRECTION_PENDING", correction_transactions=len(transactions))
    print("queued correction rebuild for {} transactions".format(len(transactions)))


def rebuild_pair(args: argparse.Namespace) -> None:
    store = ExperimentStore(args.session)
    job = store.read_job(args.demo_id)
    if job["status"] not in {"READY", "INTERACTING", "CORRECTION_PENDING"}:
        raise SystemExit("demo is not available for correction rebuild")
    demo_dir = store.demo_dir(args.demo_id)
    transactions = read_jsonl(demo_dir / "interactive" / "transactions.jsonl")
    if not transactions:
        raise SystemExit("no transactions recorded")
    baseline = load_bundle(demo_dir / "models" / "baseline_bundle.pkl")
    ilosa = baseline
    safeilosa = baseline
    for transaction in transactions:
        ilosa = apply_transaction(ilosa, transaction)
        safeilosa = apply_transaction(safeilosa, transaction)
    assert_intent_equal(ilosa, safeilosa)
    interactive = demo_dir / "interactive"
    ilosa_path = interactive / "ilosa_updated_bundle.pkl"
    safe_path = interactive / "safeilosa_updated_bundle.pkl"
    atomic_pickle(ilosa_path, ilosa)
    atomic_pickle(safe_path, safeilosa)
    # The shared rebuild is the artifact the remote worker must reproduce.
    shared_path = rebuild_from_transactions(demo_dir, transactions, label="shared")
    shared = load_bundle(shared_path)
    assert_intent_equal(ilosa, shared)
    atomic_json(
        interactive / "paired_rebuild.json",
        {
            "status": "COMPLETE",
            "transactions": len(transactions),
            "ilosa_bundle_sha256": sha256(ilosa_path),
            "safeilosa_bundle_sha256": sha256(safe_path),
            "shared_bundle_sha256": sha256(shared_path),
            "paired_intent_equal": True,
        },
    )
    if job["status"] == "READY":
        store.transition(args.demo_id, "INTERACTING")
    store.transition(args.demo_id, "CORRECTION_PENDING")
    store.transition(args.demo_id, "COMPLETE")
    print(interactive / "paired_rebuild.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    transaction = subparsers.add_parser("record-transaction")
    transaction.add_argument("--session", type=Path, required=True)
    transaction.add_argument("--demo-id", required=True)
    transaction.add_argument("--x-m", type=float, nargs=3, required=True)
    transaction.add_argument("--delta-increment-m", type=float, nargs=3, required=True)
    transaction.add_argument(
        "--stiffness-increment-n-per-m", type=float, nargs=3, required=True
    )
    transaction.add_argument("--theta", type=float, default=0.4)
    transaction.set_defaults(function=record_transaction)
    rebuild = subparsers.add_parser("rebuild-pair")
    rebuild.add_argument("--session", type=Path, required=True)
    rebuild.add_argument("--demo-id", required=True)
    rebuild.set_defaults(function=rebuild_pair)
    finish = subparsers.add_parser("finish", help="mark recorded transactions ready for rebuild")
    finish.add_argument("--session", type=Path, required=True)
    finish.add_argument("--demo-id", required=True)
    finish.set_defaults(function=finish_interaction)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
