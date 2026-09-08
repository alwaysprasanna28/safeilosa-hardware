#!/usr/bin/env python3
"""Analysis for Experiment 1: paired per-demo differences.

The existing Table III reports mean +/- std per arm and then explains the large
spread as "most demos have small or no corrections while a minority with large
corrections dominate the peak".  That between-demo variance is exactly what a
paired design cancels: each demonstration contributes one difference, computed
between two arms that ran on the same fixture minutes apart with provably
identical learned intent.

So the statistic here is the per-demo difference, tested with a two-sided
Wilcoxon signed-rank test (no normality assumption, and robust to the handful
of high-correction demos that dominate the mean).  Effect size is reported as
the matched-pairs rank-biserial correlation, and a bootstrap gives a
confidence interval on the median difference.

Trials whose intent fingerprints disagree, or that did not run to completion,
are excluded and counted -- never silently averaged in.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hardware.paired_execution import (  # noqa: E402
    read_manifest,
    verify_intent_equality,
)

CONTROL_DT_DEFAULT = 0.01


# --------------------------------------------------------------------------
# per-trial metrics
# --------------------------------------------------------------------------


def trial_metrics(trial_dir: Path, control_dt: float) -> dict:
    """Reduce one trial's logs to the pre-registered outcome measures."""
    record = json.loads((trial_dir / "trial.json").read_text())
    metrics: dict[str, float] = {}
    path = trial_dir / "execution.npz"
    if not path.exists():
        return {"record": record, "metrics": metrics}
    with np.load(path, allow_pickle=False) as archive:
        available = set(archive.files)

        if "torque_tau_d_commanded" in available and "torque_tau_limit_nm" in available:
            limits = np.asarray(archive["torque_tau_limit_nm"], dtype=float)
            utilisation = np.abs(archive["torque_tau_d_commanded"]) / limits
            per_step = np.max(utilisation, axis=1)
            metrics["peak_torque_utilisation"] = float(np.max(per_step))
            metrics["mean_torque_utilisation"] = float(np.mean(per_step))
            metrics["torque_saturation_rate"] = float(np.mean(per_step >= 1.0))
        if "torque_rate_saturated" in available:
            metrics["rate_saturation_rate"] = float(
                np.mean(archive["torque_rate_saturated"] > 0.5)
            )
        if "torque_wrench_ext" in available:
            force = np.linalg.norm(archive["torque_wrench_ext"][:, :3], axis=1)
            metrics["peak_contact_force_n"] = float(np.max(force))
        if "execution_K" in available:
            stiffness = np.asarray(archive["execution_K"], dtype=float)
            if len(stiffness) > 1:
                rate = np.linalg.norm(
                    np.gradient(stiffness, control_dt, axis=0), axis=1
                )
                metrics["max_stiffness_rate"] = float(np.max(rate))
            metrics["min_stiffness_eigenvalue"] = float(np.min(stiffness))
        if "execution_certificate_residual" in available:
            residual = np.asarray(archive["execution_certificate_residual"], float)
            metrics["certificate_violation_rate"] = float(np.mean(residual > 1e-9))
            metrics["max_certificate_residual"] = float(np.max(residual))
        if "execution_beta" in available:
            beta = np.asarray(archive["execution_beta"], dtype=float)
            metrics["min_beta"] = float(np.min(beta))
            metrics["mean_beta"] = float(np.mean(beta))
        if "execution_governor_active" in available:
            metrics["governor_active_fraction"] = float(
                np.mean(archive["execution_governor_active"] > 0.5)
            )
    outcome = record.get("outcome", {})
    if isinstance(outcome, dict) and "goal_error_m" in outcome:
        metrics["goal_error_m"] = float(outcome["goal_error_m"])
    return {"record": record, "metrics": metrics}


# --------------------------------------------------------------------------
# paired statistics
# --------------------------------------------------------------------------


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks of ``values`` with tied entries sharing their mean rank.

    ``argsort(argsort(x))`` assigns ORDINAL ranks, which breaks ties by input
    position.  For signed-rank statistics that is wrong twice over: the test
    statistic depends on the order the pairs happen to be listed in, and the
    null distribution no longer matches the ranks actually used.
    """
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.shape[0], dtype=float)
    start = 0
    while start < len(sorted_values):
        stop = start
        while stop + 1 < len(sorted_values) and (
            sorted_values[stop + 1] == sorted_values[start]
        ):
            stop += 1
        ranks[order[start : stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def wilcoxon_signed_rank(differences: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank test.

    Uses scipy when available; otherwise falls back to a deterministic
    permutation test on the signs, so the analysis still runs on a machine
    without scipy rather than silently reporting nothing.
    """
    differences = np.asarray(differences, dtype=float)
    nonzero = differences[differences != 0.0]
    n = len(nonzero)
    if n < 1:
        return {"n": 0, "p_value": float("nan"), "method": "none (all differences zero)"}
    absolute = np.abs(nonzero)
    tied = bool(len(np.unique(absolute)) != len(absolute))
    if np.all(nonzero > 0.0) or np.all(nonzero < 0.0):
        # Every nonzero difference has the same sign, so W = min(W+, W-) = 0 and
        # the two-sided conditional p-value is closed form: of the 2**m equally
        # likely sign assignments exactly two are this extreme.  Exact for any
        # m, unaffected by tied absolute ranks, and computable where sign
        # enumeration is not.  This is the calibration the manuscript reports.
        return {"n": n, "statistic": 0.0,
                "p_value": float(2.0 ** (1 - n)),
                "zeros_dropped": int(np.sum(differences == 0.0)),
                "tied_absolute_differences": tied,
                "method": "exact conditional sign-flip (one-signed differences)"}
    # With tied absolute differences a library "exact" option is not exact: the
    # tabulated distribution assumes distinct ranks.  For a tractable number of
    # nonzero pairs, enumerate the sign assignments over the AVERAGE ranks that
    # are actually used, which is exact conditional on the observed ranks and is
    # the calibration the manuscript reports.  Fall through to it below.
    if not (tied and n <= 20):
        try:
            from scipy.stats import wilcoxon

            statistic, p_value = wilcoxon(nonzero, alternative="two-sided")
            return {"n": n, "statistic": float(statistic),
                    "p_value": float(p_value),
                    "zeros_dropped": int(np.sum(differences == 0.0)),
                    "tied_absolute_differences": tied,
                    "method": "scipy wilcoxon (auto calibration)"}
        except ImportError:
            pass
    ranks = average_ranks(absolute)
    observed = float(np.sum(ranks[nonzero > 0]))
    centre = float(ranks.sum()) / 2.0
    _, tie_counts = np.unique(absolute, return_counts=True)
    if n > 20:
        # Tie correction: repeated absolute differences reduce the variance of
        # the signed-rank sum.  Omitting it inflates z and understates p.
        variance = n * (n + 1) * (2 * n + 1) / 24.0
        variance -= float(np.sum(tie_counts ** 3 - tie_counts)) / 48.0
        from math import erfc, sqrt

        z = (observed - centre) / np.sqrt(variance)
        return {"n": n, "statistic": observed,
                "p_value": float(erfc(abs(z) / sqrt(2.0))),
                "zeros_dropped": int(np.sum(differences == 0.0)),
                "tied_absolute_differences": tied,
                "method": "normal approximation (tie-corrected)"}
    total = 0
    extreme = 0
    threshold = abs(observed - centre)
    for mask in range(1 << n):
        signs = np.array([(mask >> i) & 1 for i in range(n)], dtype=float)
        value = float(np.sum(ranks[signs > 0]))
        total += 1
        if abs(value - centre) >= threshold - 1e-12:
            extreme += 1
    return {"n": n, "statistic": observed, "p_value": extreme / total,
            "zeros_dropped": int(np.sum(differences == 0.0)),
            "tied_absolute_differences": tied,
            "method": "exact sign enumeration on average ranks"}


def rank_biserial(differences: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation: a paired effect size in [-1, 1]."""
    differences = np.asarray(differences, dtype=float)
    nonzero = differences[differences != 0.0]
    if len(nonzero) == 0:
        return 0.0
    ranks = average_ranks(np.abs(nonzero))
    total = ranks.sum()
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / total)


def bootstrap_median_ci(differences, iterations=10000, seed=0, alpha=0.05):
    values = np.asarray(differences, dtype=float)
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    medians = np.median(
        rng.choice(values, size=(iterations, len(values)), replace=True), axis=1
    )
    return (
        float(np.percentile(medians, 100 * alpha / 2)),
        float(np.percentile(medians, 100 * (1 - alpha / 2))),
    )


def paired_summary(pairs: dict[str, dict[str, dict]], metric: str, seed: int) -> dict | None:
    demos, ilosa, safe = [], [], []
    for demo_id, arms in sorted(pairs.items()):
        if metric in arms.get("ilosa", {}) and metric in arms.get("safeilosa", {}):
            demos.append(demo_id)
            ilosa.append(arms["ilosa"][metric])
            safe.append(arms["safeilosa"][metric])
    if len(demos) < 2:
        return None
    ilosa = np.asarray(ilosa, dtype=float)
    safe = np.asarray(safe, dtype=float)
    differences = safe - ilosa
    low, high = bootstrap_median_ci(differences, seed=seed)
    return {
        "metric": metric,
        "pairs": len(demos),
        "ilosa_median": float(np.median(ilosa)),
        "safeilosa_median": float(np.median(safe)),
        "median_difference": float(np.median(differences)),
        "median_difference_ci95": [low, high],
        "mean_difference": float(np.mean(differences)),
        "improved": int(np.sum(differences < 0)),
        "worsened": int(np.sum(differences > 0)),
        "tied": int(np.sum(differences == 0)),
        "effect_size_rank_biserial": rank_biserial(differences),
        "test": wilcoxon_signed_rank(differences),
    }


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def collect(experiment_root: Path, control_dt: float):
    trials, metadata = read_manifest(experiment_root / "manifest.json")
    pairs: dict[str, dict[str, dict]] = {}
    fingerprints: dict[str, dict[str, dict]] = {}
    excluded = []
    for trial in trials:
        trial_dir = experiment_root / "trials" / "trial_{:04d}".format(trial.trial_index)
        if not (trial_dir / "trial.json").exists():
            continue
        result = trial_metrics(trial_dir, control_dt)
        record = result["record"]
        if trial.status != "COMPLETE" or not record.get("complete", False):
            excluded.append({"trial": trial.trial_index, "reason": "incomplete"})
            continue
        pairs.setdefault(trial.demo_id, {})[trial.arm] = result["metrics"]
        fingerprints.setdefault(trial.demo_id, {})[trial.arm] = record["intent_fingerprint"]

    complete, mismatched = {}, []
    for demo_id, arms in pairs.items():
        if set(arms) != {"ilosa", "safeilosa"}:
            excluded.append({"demo": demo_id, "reason": "missing one arm"})
            continue
        marks = fingerprints[demo_id]
        if not verify_intent_equality(marks["ilosa"], marks["safeilosa"]):
            mismatched.append(demo_id)
            excluded.append({"demo": demo_id, "reason": "intent fingerprints differ"})
            continue
        complete[demo_id] = arms
    return complete, metadata, excluded, mismatched


METRICS = (
    "peak_torque_utilisation",
    "torque_saturation_rate",
    "rate_saturation_rate",
    "max_stiffness_rate",
    "certificate_violation_rate",
    "peak_contact_force_n",
    "goal_error_m",
)


def render(summaries, metadata, pairs, excluded, mismatched) -> str:
    lines = [
        "# Experiment 1: paired closed-loop execution comparison",
        "",
        "Both arms executed on hardware over the same recorded correction stream.",
        "Intent equality was verified per pair by hashing the GP arrays, so",
        "'identical learned intent' is checked rather than assumed.",
        "",
        "- verified pairs analysed: **{}**".format(len(pairs)),
        "- excluded: {}".format(len(excluded)),
        "- intent mismatches: {}".format(len(mismatched)),
        "- primary outcome (pre-registered): `{}`".format(
            metadata.get("primary_outcome", "unspecified")
        ),
        "- seed: {}".format(metadata.get("seed")),
        "",
        "Negative differences favour Safe-ILoSA.",
        "",
        "| Metric | n | ILoSA (med) | Safe-ILoSA (med) | Δ median [95% CI] | better/worse | effect size | p |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        low, high = summary["median_difference_ci95"]
        lines.append(
            "| `{}` | {} | {:.4g} | {:.4g} | {:.4g} [{:.4g}, {:.4g}] | {}/{} | {:.3f} | {:.4g} |".format(
                summary["metric"], summary["pairs"],
                summary["ilosa_median"], summary["safeilosa_median"],
                summary["median_difference"], low, high,
                summary["improved"], summary["worsened"],
                summary["effect_size_rank_biserial"],
                summary["test"]["p_value"],
            )
        )
    if mismatched:
        lines += ["", "**Intent mismatch (excluded, must be repeated):** " + ", ".join(mismatched)]
    lines += [
        "",
        "Limitation: the corrections were originally elicited while a human",
        "watched ILoSA execute. Holding them fixed is what isolates the",
        "execution layer, but it means this experiment does not test whether a",
        "user would teach the certified system differently.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--control-dt", type=float, default=CONTROL_DT_DEFAULT)
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args()

    pairs, metadata, excluded, mismatched = collect(
        arguments.experiment_root, arguments.control_dt
    )
    if not pairs:
        raise SystemExit(
            "no verified complete pairs yet. Run trials with "
            "run_paired_execution.py run"
        )
    summaries = [
        summary
        for summary in (paired_summary(pairs, metric, arguments.seed) for metric in METRICS)
        if summary is not None
    ]
    out_dir = arguments.output or (arguments.experiment_root / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_results.json").write_text(
        json.dumps(
            {"metadata": metadata, "pairs": len(pairs), "excluded": excluded,
             "intent_mismatches": mismatched, "summaries": summaries},
            indent=2, sort_keys=True,
        )
    )
    table = render(summaries, metadata, pairs, excluded, mismatched)
    (out_dir / "paired_results.md").write_text(table)
    print(table)
    print("written to", out_dir)


if __name__ == "__main__":
    main()
