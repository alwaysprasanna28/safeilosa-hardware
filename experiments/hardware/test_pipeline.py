#!/usr/bin/env python3
"""Integration test for the non-ROS collection/server/correction pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.hardware.pipeline import ExperimentStore, ModelConfig, sha256


ROOT = Path(__file__).resolve().parents[2]


def synthetic_raw(samples: int = 16) -> dict[str, np.ndarray]:
    time_s = np.arange(samples, dtype=float) / 10.0
    phase = np.linspace(0.0, 1.0, samples)
    return {
        "time_monotonic_s": time_s,
        "time_ros_s": 1_700_000_000.0 + time_s,
        "position_m": np.column_stack((0.4 + 0.1 * phase, 0.01 * phase, 0.3 - 0.02 * phase)),
        "orientation_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (samples, 1)),
        "joint_position_rad": np.zeros((samples, 7)),
        "gripper_width_m": np.full((samples, 1), 0.08),
    }


class PipelineTest(unittest.TestCase):
    def run_command(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, *arguments],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        )

    def test_local_training_and_paired_correction(self) -> None:
        with tempfile.TemporaryDirectory(prefix="safeilosa_pipeline_test_") as temporary:
            session = Path(temporary) / "session"
            store = ExperimentStore(session)
            store.initialize({"experiment_id": "test", "operator_id": "test"})
            store.commit_demo(
                "demo_0001",
                synthetic_raw(),
                {"task": "synthetic"},
                ModelConfig(seed=7, optimizer_restarts=0),
            )
            self.run_command(
                "experiments/hardware/dispatch_queue.py",
                "--session",
                str(session),
                "--local-worker",
            )
            self.assertEqual(store.read_job("demo_0001")["status"], "READY")
            self.run_command(
                "experiments/hardware/run_interactive_queue.py",
                "record-transaction",
                "--session",
                str(session),
                "--demo-id",
                "demo_0001",
                "--x-m",
                "0.45",
                "0.005",
                "0.29",
                "--delta-increment-m",
                "0.001",
                "0",
                "0",
                "--stiffness-increment-n-per-m",
                "5",
                "0",
                "0",
            )
            self.run_command(
                "experiments/hardware/run_interactive_queue.py",
                "rebuild-pair",
                "--session",
                str(session),
                "--demo-id",
                "demo_0001",
            )
            self.assertEqual(store.read_job("demo_0001")["status"], "COMPLETE")
            result = json.loads(
                (session / "demo_0001" / "interactive" / "paired_rebuild.json").read_text()
            )
            self.assertTrue(result["paired_intent_equal"])
            self.assertEqual(
                result["shared_bundle_sha256"],
                sha256(session / "demo_0001" / "interactive" / "shared_updated_bundle.pkl"),
            )


if __name__ == "__main__":
    unittest.main()
