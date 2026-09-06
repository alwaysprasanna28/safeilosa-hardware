#!/usr/bin/env python3
"""Server-side worker for one immutable Safe-ILoSA hardware job.

Deploy this file together with ``experiments/hardware/pipeline.py`` and the
``ILoSA`` package on the training server.  It has no ROS dependency and never
opens a robot connection.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hardware.pipeline import (
    atomic_json,
    rebuild_from_transactions,
    train_baseline,
)


def read_transactions(path: Path) -> list[dict]:
    values = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    values.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        "invalid transaction at line {}: {}".format(line_number, error)
                    ) from error
    return values


def run_train(job_dir: Path) -> None:
    result = train_baseline(job_dir)
    print(json.dumps(result, sort_keys=True))


def run_rebuild(job_dir: Path, transactions: Path) -> None:
    values = read_transactions(transactions)
    output = rebuild_from_transactions(job_dir, values)
    atomic_json(
        job_dir / "interactive" / "rebuild_result.json",
        {
            "status": "COMPLETE",
            "transactions": len(values),
            "updated_bundle": str(output.name),
        },
    )
    print(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--job-dir", type=Path, required=True)
    rebuild = subparsers.add_parser("rebuild")
    rebuild.add_argument("--job-dir", type=Path, required=True)
    rebuild.add_argument("--transactions", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "train":
            run_train(args.job_dir)
        else:
            run_rebuild(args.job_dir, args.transactions)
    except Exception as error:
        job_dir = args.job_dir
        atomic_json(
            job_dir / "result.json",
            {
                "status": "FAILED",
                "error": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
