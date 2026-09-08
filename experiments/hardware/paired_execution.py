"""Experiment 1: paired closed-loop comparison of the two execution layers.

Both arms execute on the robot.  Each receives the *same* recorded correction
stream, so the learned intent is identical and only the execution layer
differs.  That isolation is what lets a difference in measured torque or task
outcome be attributed to certified execution rather than to different learning.

Why the pairing is exact
------------------------
``InteractiveGP.update_with_k`` is applied at the transaction's **recorded**
``x_m``, not at wherever the robot happens to be.  So the sequence of GP states
is a pure function of (baseline bundle, transaction list) and is independent of
what the arm physically did.  Replaying the same list to both arms therefore
produces byte-identical intent, and :func:`verify_intent_equality` checks it on
the saved GP arrays afterwards rather than asking the reader to take it on
trust.

Each transaction also records the GP's prediction *before* it was applied
(``delta_mean_before_m``, ``stiffness_mean_before_n_per_m``).  Those are
re-checked at injection time, so a divergence is caught during the trial
instead of being discovered in the analysis.

Design controls
---------------
Arm order is randomised per demo from a seed recorded in the manifest, so
fixture drift, wear and thermal state cannot align with condition.  Trials are
presented to the operator as "System A"/"System B" so outcome scoring is blind.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments.hardware.pipeline import atomic_json, now_iso

ARMS = ("ilosa", "safeilosa")
# Presented to the operator instead of the arm name so success scoring is blind.
BLIND_LABELS = ("System A", "System B")
INTENT_FIELDS = ("X", "Y", "K_inv")


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------


@dataclass
class Trial:
    """One execution of one arm on one demonstration."""

    trial_index: int
    demo_id: str
    arm: str
    order_in_pair: int          # 0 = ran first for this demo, 1 = second
    blind_label: str
    status: str = "PENDING"
    outcome: dict[str, Any] = field(default_factory=dict)


def build_manifest(demo_ids, seed: int) -> list[Trial]:
    """Randomise arm order within each demo, deterministically from ``seed``.

    Randomising *within* a demo rather than across the session keeps the pair
    adjacent in time, so slow drift affects both arms of a pair almost equally
    and cancels in the paired difference.
    """
    rng = random.Random(seed)
    trials: list[Trial] = []
    index = 0
    for demo_id in demo_ids:
        order = list(ARMS)
        rng.shuffle(order)
        for position, arm in enumerate(order):
            trials.append(
                Trial(
                    trial_index=index,
                    demo_id=demo_id,
                    arm=arm,
                    order_in_pair=position,
                    blind_label=BLIND_LABELS[position],
                )
            )
            index += 1
    return trials


def write_manifest(path: Path, trials: list[Trial], metadata: dict) -> None:
    atomic_json(
        path,
        {
            "created_at": now_iso(),
            "schema": "safeilosa_experiment1_manifest_v1",
            **metadata,
            "trials": [asdict(trial) for trial in trials],
        },
    )


def read_manifest(path: Path) -> tuple[list[Trial], dict]:
    payload = json.loads(path.read_text())
    trials = [Trial(**row) for row in payload["trials"]]
    metadata = {k: v for k, v in payload.items() if k != "trials"}
    return trials, metadata


def update_trial(path: Path, trial: Trial) -> None:
    payload = json.loads(path.read_text())
    for row in payload["trials"]:
        if row["trial_index"] == trial.trial_index:
            row.update(asdict(trial))
            break
    else:
        raise KeyError("trial {} is not in the manifest".format(trial.trial_index))
    atomic_json(path, payload)


# --------------------------------------------------------------------------
# deterministic correction injection
# --------------------------------------------------------------------------


def load_transactions(demo_dir: Path) -> list[dict]:
    path = demo_dir / "interactive" / "transactions.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def transaction_schedule(
    transactions: list[dict], total_steps: int
) -> dict[int, list[dict]]:
    """Map each transaction to the control step at which it is injected.

    ``control_step`` is used when present (recorded by the current logger).
    Sessions collected before that field existed fall back to the ISO
    ``created_at`` timestamps, which have one-second resolution -- coarse, but
    identical for both arms, which is what pairing actually requires.  If
    neither is usable the transactions are spread uniformly, which is still
    deterministic and still identical across arms.
    """
    if not transactions:
        return {}
    steps: list[int] | None = None

    if all("control_step" in t and t["control_step"] >= 0 for t in transactions):
        steps = [int(t["control_step"]) for t in transactions]
    else:
        stamps = [t.get("created_at") for t in transactions]
        if all(stamps):
            import datetime

            parsed = [
                datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
                for value in stamps
            ]
            origin = parsed[0]
            rate_hz = 100.0
            steps = [
                int((value - origin).total_seconds() * rate_hz) for value in parsed
            ]

    if steps is None:
        spacing = max(1, total_steps // (len(transactions) + 1))
        steps = [spacing * (i + 1) for i in range(len(transactions))]

    # Keep the recorded order even if two land on the same step, and never
    # schedule past the end of the trial: a dropped correction would silently
    # break the pairing.
    schedule: dict[int, list[dict]] = {}
    previous = -1
    for step, transaction in zip(steps, transactions):
        step = max(0, min(int(step), total_steps - 1))
        step = max(step, previous)
        previous = step
        schedule.setdefault(step, []).append(transaction)
    return schedule


def apply_transaction_live(robot, transaction: dict, tolerance: float = 1e-8) -> None:
    """Apply one recorded correction to the robot's live GPs, exactly.

    Verifies the GP's current prediction against the values recorded before the
    original update.  A mismatch means the replay has diverged from the session
    it claims to reproduce, and the trial is void -- so this raises rather than
    carrying on with a quietly different policy.
    """
    x = np.asarray(transaction["x_m"], dtype=float).reshape(1, 3)
    delta_mean, _, _ = robot.Delta.predict(x)
    stiffness_mean, _, _ = robot.Stiffness.predict(x, return_std=False)
    expected_delta = np.asarray(transaction["delta_mean_before_m"], dtype=float)
    expected_stiffness = np.asarray(
        transaction["stiffness_mean_before_n_per_m"], dtype=float
    )
    if not np.allclose(delta_mean[0], expected_delta, atol=tolerance):
        raise ValueError(
            "replay diverged: attractor intent at {} is {}, recorded {}".format(
                x[0].tolist(), delta_mean[0].tolist(), expected_delta.tolist()
            )
        )
    if not np.allclose(stiffness_mean[0], expected_stiffness, atol=tolerance):
        raise ValueError(
            "replay diverged: stiffness intent at {} is {}, recorded {}".format(
                x[0].tolist(), stiffness_mean[0].tolist(), expected_stiffness.tolist()
            )
        )
    uncertain = bool(transaction["is_uncertain"])
    robot.Delta.update_with_k(
        x=x,
        mu=delta_mean[0],
        epsilon_mu=np.asarray(transaction["delta_increment_m"], dtype=float),
        is_uncertain=uncertain,
    )
    robot.Stiffness.update_with_k(
        x=x,
        mu=stiffness_mean[0],
        epsilon_mu=np.asarray(
            transaction["stiffness_increment_n_per_m"], dtype=float
        ),
        is_uncertain=uncertain,
    )


def make_step_hook(
    robot, schedule: dict[int, list[dict]], applied: list[int]
) -> Callable[[int], None]:
    """Injector passed to ``ILoSA.Replay_Control`` as ``on_step``.

    A correction updates the GPs *and* notifies the execution layer, so the
    certified arm adapts its discretionary slack exactly where the original
    session had a correction.  Both effects land after the current command and
    first influence the next one, which is the convention ``Replay_Control``
    documents.  Without the notification the adaptation parameters stay at
    zero for the whole trial and the learned factors are identically zero.
    """

    def on_step(index: int) -> None:
        for transaction in schedule.get(index, ()):
            apply_transaction_live(robot, transaction)
            applied.append(index)
            layer = getattr(robot, "execution_layer", None)
            notify = getattr(layer, "notify_correction", None)
            if notify is not None:
                notify()

    return on_step


# --------------------------------------------------------------------------
# pairing verification
# --------------------------------------------------------------------------


def intent_fingerprint(delta_gp, stiffness_gp) -> dict[str, str]:
    """Hash of the GP arrays that define the learned intent.

    Comparing hashes rather than eyeballing plots is what turns "identical by
    construction" into a checkable claim.
    """
    import hashlib

    fingerprint = {}
    for name, gp in (("Delta", delta_gp), ("Stiffness", stiffness_gp)):
        digest = hashlib.sha256()
        for attribute in INTENT_FIELDS:
            array = np.ascontiguousarray(
                np.asarray(getattr(gp, attribute), dtype=float)
            )
            digest.update(attribute.encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        fingerprint[name] = digest.hexdigest()
    return fingerprint


def verify_intent_equality(left: dict[str, str], right: dict[str, str]) -> bool:
    return all(left.get(key) == right.get(key) for key in ("Delta", "Stiffness"))
