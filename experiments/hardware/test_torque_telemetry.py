#!/usr/bin/env python3
"""Tests for the joint-torque telemetry capture, schema, and metrics.

These run without ROS: the message layout is exercised through the same
pack/unpack path the subscriber uses, so a layout mistake is caught here
rather than after a hardware session.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.hardware.pipeline import (
    SCHEMA_VERSION,
    TORQUE_STREAM_FIELDS,
    ExperimentStore,
    ModelConfig,
    validate_raw,
    validate_torque,
)
from experiments.hardware.test_pipeline import synthetic_raw
from ILoSA.torque_telemetry import _WIDTH, stream_health, unpack_rows


def synthetic_torque(samples: int = 64, rate_hz: float = 1000.0, seed: int = 0):
    """A well-formed torque stream obeying the controller's invariants."""
    rng = np.random.default_rng(seed)
    rows = np.zeros((samples, _WIDTH))
    rows[:, 0] = np.arange(samples) / rate_hz
    rows[:, 1] = 1_700_000_000.0 + np.arange(samples) / rate_hz
    offset = 2
    for _, size in (
        ("q", 7), ("dq", 7), ("tau_J", 7), ("tau_J_d", 7), ("tau_ext", 7),
        ("tau_d_unsat", 7), ("tau_d_cmd", 7), ("tau_task", 7), ("tau_bias", 7),
        ("jacobian", 42), ("error", 6), ("velocity", 6), ("wrench", 6),
        ("stiffness", 6), ("damping", 6), ("mass", 49), ("coriolis", 7),
        ("gravity", 7),
    ):
        rows[:, offset : offset + size] = rng.normal(0.0, 0.5, (samples, size))
        offset += size
    arrays = unpack_rows(rows)
    # The controller guarantees this decomposition; the validator checks it.
    arrays["torque_tau_d_unsaturated"] = (
        arrays["torque_tau_task"] + arrays["torque_tau_bias"]
    )
    arrays["torque_rate_saturated"] = np.zeros(samples)
    arrays["torque_limit_saturated"] = np.zeros(samples)
    arrays["torque_max_torque_utilisation"] = rng.random(samples)
    arrays["torque_tau_limit_nm"] = np.array([87.0] * 4 + [12.0] * 3)
    arrays["torque_tau_rate_limit_nm"] = np.full(7, 1.0)
    return arrays


class TorqueLayoutTest(unittest.TestCase):
    def test_jacobian_is_unpacked_column_major(self) -> None:
        # libfranka hands out the 6x7 zero Jacobian column-major, and the
        # controller copies it in that order. Getting this wrong silently
        # transposes every torque the governor computes.
        jacobian = np.arange(42, dtype=float).reshape(6, 7)
        row = np.zeros(_WIDTH)
        row[1] = 1.0
        start = 2 + 7 * 9
        row[start : start + 42] = jacobian.flatten(order="F")
        unpacked = unpack_rows(np.vstack([row, row]))["torque_jacobian"]
        self.assertEqual(unpacked.shape, (2, 6, 7))
        np.testing.assert_array_equal(unpacked[0], jacobian)

    def test_mass_is_unpacked_column_major(self) -> None:
        # The task-space inertia Lambda = (J M^-1 J^T)^-1 is what the
        # certificate's shaped inertia is built from, so a transposed or
        # mis-strided M silently corrupts every energy and Assumption-1 plot.
        mass = np.arange(49, dtype=float).reshape(7, 7)
        row = np.zeros(_WIDTH)
        row[1] = 1.0
        start = 2 + 7 * 9 + 42 + 6 * 5
        row[start : start + 49] = mass.flatten(order="F")
        unpacked = unpack_rows(np.vstack([row, row]))["torque_mass"]
        self.assertEqual(unpacked.shape, (2, 7, 7))
        np.testing.assert_array_equal(unpacked[0], mass)

    def test_shaped_inertia_is_recoverable(self) -> None:
        # The point of logging M: without it the replay must assume H = I.
        arrays = synthetic_torque(samples=4)
        jacobian = arrays["torque_jacobian"][0][:3, :]
        mass = arrays["torque_mass"][0]
        mass = mass @ mass.T + 7.0 * np.eye(7)      # a valid, invertible M
        task_inertia = np.linalg.inv(jacobian @ np.linalg.inv(mass) @ jacobian.T)
        self.assertEqual(task_inertia.shape, (3, 3))
        self.assertTrue(np.all(np.linalg.eigvalsh(task_inertia) > 0.0))

    def test_every_declared_field_is_produced(self) -> None:
        arrays = synthetic_torque()
        for name in TORQUE_STREAM_FIELDS:
            self.assertIn(name, arrays)

    def test_stream_health_reports_the_capture_rate(self) -> None:
        health = stream_health(synthetic_torque(samples=1000, rate_hz=1000.0))
        self.assertTrue(health["usable"])
        self.assertAlmostEqual(health["measured_rate_hz"], 1000.0, places=3)


class TorqueValidationTest(unittest.TestCase):
    def test_valid_stream_is_accepted(self) -> None:
        qc = validate_torque(synthetic_torque())
        self.assertTrue(qc["present"])
        self.assertLess(qc["torque_decomposition_residual_nm"], 1e-9)

    def test_absent_torque_is_reported_not_raised(self) -> None:
        self.assertEqual(validate_torque({}), {"present": False})

    def test_absent_torque_is_rejected_when_required(self) -> None:
        # This is the guard that stops another kinematics-only session.
        with self.assertRaises(ValueError):
            validate_torque({}, require=True)

    def test_broken_decomposition_is_rejected(self) -> None:
        arrays = synthetic_torque()
        arrays["torque_tau_bias"] = arrays["torque_tau_bias"] + 1.0
        with self.assertRaises(ValueError):
            validate_torque(arrays)

    def test_partial_torque_group_is_rejected(self) -> None:
        arrays = synthetic_torque()
        del arrays["torque_jacobian"]
        with self.assertRaises(ValueError):
            validate_torque(arrays)

    def test_non_monotonic_timestamps_are_rejected(self) -> None:
        arrays = synthetic_torque()
        arrays["torque_time_monotonic_s"][5] = arrays["torque_time_monotonic_s"][4]
        with self.assertRaises(ValueError):
            validate_torque(arrays)


class RawArchiveTest(unittest.TestCase):
    def test_v1_kinematics_only_archive_still_validates(self) -> None:
        # The existing sessions must keep loading; the paper's current numbers
        # are computed from them.
        qc = validate_raw(synthetic_raw())
        self.assertTrue(qc["accepted"])
        self.assertFalse(qc["torque"]["present"])

    def test_v2_archive_carries_torque_qc(self) -> None:
        arrays = synthetic_raw()
        arrays.update(synthetic_torque())
        qc = validate_raw(arrays, require_torque=True)
        self.assertEqual(qc["schema_version"], SCHEMA_VERSION)
        self.assertTrue(qc["torque"]["present"])
        self.assertEqual(qc["samples"], 16)
        self.assertEqual(qc["torque"]["samples"], 64)

    def test_commit_demo_can_require_torque(self) -> None:
        with tempfile.TemporaryDirectory(prefix="safeilosa_torque_test_") as temporary:
            store = ExperimentStore(Path(temporary) / "session")
            store.initialize({"experiment_id": "test", "operator_id": "test"})
            with self.assertRaises(ValueError):
                store.commit_demo(
                    "demo_0001",
                    synthetic_raw(),
                    {"task": "synthetic"},
                    ModelConfig(seed=7, optimizer_restarts=0),
                    require_torque=True,
                )
            arrays = synthetic_raw()
            arrays.update(synthetic_torque())
            store.commit_demo(
                "demo_0002",
                arrays,
                {"task": "synthetic"},
                ModelConfig(seed=7, optimizer_restarts=0),
                require_torque=True,
            )
            with np.load(
                store.demo_dir("demo_0002") / "raw_demo.npz", allow_pickle=False
            ) as archive:
                self.assertIn("torque_jacobian", archive.files)
                self.assertEqual(archive["torque_jacobian"].shape, (64, 6, 7))


class GovernorEngagementTest(unittest.TestCase):
    """The governor must actually bound the torque once it is given inputs."""

    def _layer_torque(self, use_governor: bool):
        from experiments.hardware.torque_metrics import joint_torque
        from experiments.safeilosa_core import PaperSafeILoSALayer, SafeILoSAConfig

        rng = np.random.default_rng(3)
        limits = np.array([87.0] * 4 + [12.0] * 3)
        jacobian = rng.normal(0.0, 0.4, (3, 7))
        bias = np.zeros(7)
        # A large error against a stiff intent: without a governor this
        # demands far more joint torque than the arm can produce.
        error = np.array([0.08, -0.05, 0.06])
        velocity = np.array([0.2, -0.1, 0.15])
        intent = np.full(3, 1800.0)

        config = SafeILoSAConfig(
            dt=0.01,
            alpha=6.0,
            gamma=1.5,
            use_governor=use_governor,
            use_wrench_clamp=use_governor,
        )
        layer = PaperSafeILoSALayer(np.eye(3), np.diag(intent), config)
        peak = 0.0
        for index in range(50):
            result = layer.step(
                intent,
                phase=index / 50.0,
                task_error=error,
                velocity=velocity,
                jacobian=jacobian,
                torque_bias=bias,
                torque_limits=limits,
            )
            torque = joint_torque(
                jacobian,
                result["K"],
                result["D"],
                error,
                velocity,
                bias,
                scale=result["wrench_clamp_scale"] * result["energy_scale"],
            )
            peak = max(peak, float(np.max(np.abs(torque) / limits)))
        return peak

    def test_governor_bounds_torque_that_is_otherwise_infeasible(self) -> None:
        without = self._layer_torque(use_governor=False)
        with_governor = self._layer_torque(use_governor=True)
        self.assertGreater(without, 1.0, "the test case must be infeasible")
        self.assertLessEqual(with_governor, 1.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
