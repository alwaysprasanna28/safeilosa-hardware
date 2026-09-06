#!/usr/bin/env python3
"""Tests for Experiment 1: manifest, determinism, pairing and statistics.

These run without ROS.  The robot is replaced by a stub that exposes the same
Delta/Stiffness GPs, so the determinism and pairing guarantees are exercised
against the real GP update path rather than a mock of it.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.hardware.analyze_paired_execution import (
    bootstrap_median_ci,
    paired_summary,
    rank_biserial,
    wilcoxon_signed_rank,
)
from experiments.hardware.paired_execution import (
    ARMS,
    apply_transaction_live,
    build_manifest,
    intent_fingerprint,
    read_manifest,
    transaction_schedule,
    verify_intent_equality,
    write_manifest,
)


class ManifestTest(unittest.TestCase):
    def test_every_demo_gets_both_arms(self) -> None:
        trials = build_manifest([f"demo_{i:04d}" for i in range(1, 11)], seed=7)
        self.assertEqual(len(trials), 20)
        for demo in {t.demo_id for t in trials}:
            arms = sorted(t.arm for t in trials if t.demo_id == demo)
            self.assertEqual(arms, sorted(ARMS))

    def test_order_is_randomised_but_reproducible(self) -> None:
        demos = [f"demo_{i:04d}" for i in range(1, 41)]
        a = build_manifest(demos, seed=11)
        b = build_manifest(demos, seed=11)
        c = build_manifest(demos, seed=12)
        self.assertEqual([t.arm for t in a], [t.arm for t in b])
        self.assertNotEqual([t.arm for t in a], [t.arm for t in c])

    def test_arm_order_is_balanced_enough_to_not_confound(self) -> None:
        # If one arm nearly always ran first, order would be confounded with
        # condition and drift could masquerade as an effect.
        demos = [f"demo_{i:04d}" for i in range(1, 201)]
        trials = build_manifest(demos, seed=3)
        first = [t.arm for t in trials if t.order_in_pair == 0]
        share = first.count("ilosa") / len(first)
        self.assertGreater(share, 0.4)
        self.assertLess(share, 0.6)

    def test_manifest_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            trials = build_manifest(["demo_0001", "demo_0002"], seed=5)
            write_manifest(path, trials, {"session": "/tmp/x", "seed": 5})
            loaded, metadata = read_manifest(path)
            self.assertEqual(metadata["seed"], 5)
            self.assertEqual([t.arm for t in loaded], [t.arm for t in trials])


class ScheduleTest(unittest.TestCase):
    def test_control_step_is_preferred(self) -> None:
        tx = [{"control_step": 5}, {"control_step": 40}]
        self.assertEqual(sorted(transaction_schedule(tx, 100)), [5, 40])

    def test_falls_back_to_timestamps(self) -> None:
        tx = [
            {"control_step": -1, "created_at": "2026-07-22T01:46:59Z"},
            {"control_step": -1, "created_at": "2026-07-22T01:47:04Z"},
        ]
        schedule = transaction_schedule(tx, 2000)
        self.assertEqual(sorted(schedule), [0, 500])   # 5 s apart at 100 Hz

    def test_no_correction_is_ever_dropped(self) -> None:
        # Losing a correction would silently break the pairing.
        tx = [{"control_step": 10_000 + i} for i in range(7)]
        schedule = transaction_schedule(tx, 50)
        self.assertEqual(sum(len(v) for v in schedule.values()), 7)
        self.assertTrue(all(step < 50 for step in schedule))

    def test_schedule_is_identical_for_both_arms(self) -> None:
        tx = [{"control_step": -1, "created_at": "2026-07-22T01:46:5%dZ" % i}
              for i in range(5)]
        self.assertEqual(transaction_schedule(tx, 900), transaction_schedule(tx, 900))

    def test_recorded_order_is_preserved(self) -> None:
        tx = [{"control_step": 30, "id": "a"}, {"control_step": 10, "id": "b"}]
        schedule = transaction_schedule(tx, 100)
        flat = [t["id"] for step in sorted(schedule) for t in schedule[step]]
        self.assertEqual(flat, ["a", "b"])


def _gp_pair(seed: int = 0):
    """Two independent GPs trained identically, as the two arms would load."""
    from ILoSA.gaussian_process import InteractiveGP
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    rng = np.random.default_rng(seed)
    X = np.cumsum(rng.normal(0, 0.01, (25, 3)), axis=0) + np.array([0.4, 0.0, 0.3])
    Y = rng.normal(0, 0.005, (25, 3))
    kernel = ConstantKernel(0.01, [0.0005, 0.04]) * RBF([0.1] * 3, [0.025, 0.2]) \
        + WhiteKernel(0.00025, [0.0001, 0.0005])
    gp = InteractiveGP(X=X, Y=Y, y_lim=[-0.04, 0.04], kernel=kernel,
                       n_restarts_optimizer=0)
    gp.fit()
    return gp


class Stub:
    """Minimal stand-in for the robot: only the GPs matter here."""

    def __init__(self, delta, stiffness):
        self.Delta = delta
        self.Stiffness = stiffness


class DeterminismTest(unittest.TestCase):
    """The core guarantee: same transactions -> byte-identical intent."""

    def _transaction(self, robot, x, d_inc, k_inc):
        x = np.asarray(x, dtype=float).reshape(1, 3)
        delta_mean, sigma, _ = robot.Delta.predict(x)
        stiffness_mean, _, _ = robot.Stiffness.predict(x, return_std=False)
        return {
            "x_m": x[0].tolist(),
            "delta_mean_before_m": np.asarray(delta_mean[0]).tolist(),
            "stiffness_mean_before_n_per_m": np.asarray(stiffness_mean[0]).tolist(),
            "is_uncertain": False,
            "delta_increment_m": list(d_inc),
            "stiffness_increment_n_per_m": list(k_inc),
        }

    def test_replaying_the_same_stream_gives_identical_intent(self) -> None:
        left = Stub(_gp_pair(0), _gp_pair(1))
        right = Stub(_gp_pair(0), _gp_pair(1))
        self.assertTrue(
            verify_intent_equality(
                intent_fingerprint(left.Delta, left.Stiffness),
                intent_fingerprint(right.Delta, right.Stiffness),
            ),
            "identically constructed GPs must start equal",
        )
        source = Stub(_gp_pair(0), _gp_pair(1))
        transactions = []
        for i in range(6):
            point = source.Delta.X[i * 3]
            tx = self._transaction(source, point, [0.002, 0, 0], [5.0, 0, 0])
            apply_transaction_live(source, tx)
            transactions.append(tx)

        for arm in (left, right):
            for tx in transactions:
                apply_transaction_live(arm, tx)

        self.assertTrue(
            verify_intent_equality(
                intent_fingerprint(left.Delta, left.Stiffness),
                intent_fingerprint(right.Delta, right.Stiffness),
            ),
            "both arms must end with byte-identical learned intent",
        )

    def test_divergent_replay_is_rejected(self) -> None:
        robot = Stub(_gp_pair(0), _gp_pair(1))
        tx = self._transaction(robot, robot.Delta.X[0], [0.002, 0, 0], [5.0, 0, 0])
        tx["delta_mean_before_m"] = [9.0, 9.0, 9.0]
        with self.assertRaises(ValueError):
            apply_transaction_live(robot, tx)

    def test_fingerprint_detects_a_single_extra_correction(self) -> None:
        left = Stub(_gp_pair(0), _gp_pair(1))
        right = Stub(_gp_pair(0), _gp_pair(1))
        tx = self._transaction(left, left.Delta.X[2], [0.002, 0, 0], [5.0, 0, 0])
        apply_transaction_live(left, tx)
        self.assertFalse(
            verify_intent_equality(
                intent_fingerprint(left.Delta, left.Stiffness),
                intent_fingerprint(right.Delta, right.Stiffness),
            )
        )


class StatisticsTest(unittest.TestCase):
    def test_wilcoxon_detects_a_consistent_shift(self) -> None:
        rng = np.random.default_rng(0)
        differences = -np.abs(rng.normal(1.0, 0.2, 30))
        result = wilcoxon_signed_rank(differences)
        self.assertLess(result["p_value"], 0.001)

    def test_wilcoxon_finds_nothing_in_noise(self) -> None:
        rng = np.random.default_rng(1)
        result = wilcoxon_signed_rank(rng.normal(0.0, 1.0, 40))
        self.assertGreater(result["p_value"], 0.05)

    def test_rank_biserial_sign_follows_the_effect(self) -> None:
        self.assertLess(rank_biserial(np.array([-1.0, -2.0, -3.0, 0.5])), 0)
        self.assertGreater(rank_biserial(np.array([1.0, 2.0, 3.0, -0.5])), 0)

    def test_bootstrap_ci_brackets_the_median(self) -> None:
        rng = np.random.default_rng(2)
        values = rng.normal(-5.0, 1.0, 60)
        low, high = bootstrap_median_ci(values, iterations=2000, seed=3)
        self.assertLess(low, np.median(values))
        self.assertGreater(high, np.median(values))

    def test_pairing_beats_unpaired_on_the_real_variance_pattern(self) -> None:
        # Mirrors Table III: huge between-demo spread, consistent within-pair
        # effect. This is why the paired analysis matters.
        rng = np.random.default_rng(4)
        base = np.abs(rng.normal(1300, 1000, 40))
        pairs = {
            f"demo_{i:04d}": {
                "ilosa": {"m": base[i]},
                "safeilosa": {"m": base[i] * 0.5},
            }
            for i in range(40)
        }
        summary = paired_summary(pairs, "m", seed=0)
        self.assertEqual(summary["pairs"], 40)
        self.assertEqual(summary["worsened"], 0)
        self.assertLess(summary["test"]["p_value"], 1e-6)

    def test_metric_missing_on_one_arm_is_skipped(self) -> None:
        pairs = {"demo_0001": {"ilosa": {"m": 1.0}, "safeilosa": {}}}
        self.assertIsNone(paired_summary(pairs, "m", seed=0))


if __name__ == "__main__":
    unittest.main()
