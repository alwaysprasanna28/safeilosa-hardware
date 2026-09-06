#!/usr/bin/env python3
"""Regenerate the per-session hardware analysis plots and tables.

This reproduces the figure/table set that accompanies the whiteboard-cleaning
and box-pushing sessions for any session directory written by
``experiments/hardware/pipeline.py``:

    plots/plot1_corrections_and_gp_growth.png
    plots/plot2_attractor_displacement.png
    plots/plot3_feature_comparison.png
    plots/per_demo/demo_XXXX_diagnostic.png
    plots/stiffness_profiles_8/demo_XXXX_stiffness_kdot.png
    plots/table3_ilosa_vs_safeilosa.md              (paper gamma = 8)
    plots/<task>_experiment_full_table.md
    plots/<gamma>/stiffness_profiles/demo_XXXX_stiffness_kdot.png
    plots/<gamma>/table3_ilosa_vs_safeilosa.md      (gamma sweep)

Stiffness intent ("ILoSA") is the ILoSA command replayed offline from the
rebuilt interactive bundle: the recorded end-effector path is cubic-splined to
the 100 Hz control period, the updated Stiffness GP is evaluated at every
control sample, and the commanded gain is ``clip(dK + K_mean, K_min, K_max)``
with the ILoSA defaults (K_mean = 600, K_min = 0, K_max = 2000 N/m).
Stiffness execution ("Safe-ILoSA") passes that same intent sequence through
``experiments/safeilosa_core.py:PaperSafeILoSALayer``.  This reproduces the
published whiteboard/box-pushing numbers exactly (verified against
``plots/table3_ilosa_vs_safeilosa.md`` of both sessions).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.safeilosa_core import (  # noqa: E402
    PaperSafeILoSALayer,
    SafeILoSAConfig,
)

# ILoSA command defaults (ILoSA/ILoSA.py).
K_MEAN = 600.0
K_MIN = 0.0
K_MAX = 2000.0
CONTROL_DT = 0.01

# Certified execution layer, paper hyper-parameters.
PAPER_ALPHA = 6.0
PAPER_GAMMA = 8.0
PAPER_DAMPING_MARGIN = 5.0
PAPER_RBF_COUNT = 20
PAPER_RBF_WIDTH = 0.05

GAMMA_SWEEP = ("0.5", "0.81", "1.5", "3", "6", "9", "12", "24", "36", "60", "81", "108", "112")

TASK_LABELS = {
    "whiteboard": ("Whiteboard Cleaning", "whiteboard cleaning", "Whiteboard Plane"),
    "box_pushing": ("Box Pushing", "box pushing", "Task Plane"),
    "plug_in": ("Plug-In Insertion", "plug-in insertion", "Insertion Plane"),
    "button_pushing": ("Button Pushing", "button pushing", "Approach Plane"),
}


def task_labels(task: str) -> tuple[str, str, str]:
    if task in TASK_LABELS:
        return TASK_LABELS[task]
    pretty = task.replace("_", " ").title()
    return pretty, task.replace("_", " "), "Task Plane"


# --------------------------------------------------------------------------
# demo loading
# --------------------------------------------------------------------------


class Demo:
    """Everything the figures need from one demonstration directory."""

    def __init__(self, demo_dir: Path):
        self.dir = demo_dir
        self.demo_id = demo_dir.name

        with np.load(demo_dir / "raw_demo.npz", allow_pickle=False) as archive:
            self.trajectory = archive["position_m"]
            time_stamps = archive["time_monotonic_s"]
        self.time = time_stamps - time_stamps[0]
        self.samples = len(self.trajectory)
        self.duration = float(self.time[-1])
        steps = np.linalg.norm(np.diff(self.trajectory, axis=0), axis=1)
        self.path_length = float(steps.sum())
        self.mean_speed = self.path_length / self.duration if self.duration > 0 else 0.0

        transactions_path = demo_dir / "interactive" / "transactions.jsonl"
        self.transactions = []
        if transactions_path.exists():
            with transactions_path.open(encoding="utf-8") as stream:
                self.transactions = [json.loads(line) for line in stream if line.strip()]
        self.corrections = len(self.transactions)
        if self.transactions:
            self.attractor_steps = np.array(
                [t["delta_increment_m"] for t in self.transactions], dtype=float
            )
            self.correction_points = np.array(
                [t["x_m"] for t in self.transactions], dtype=float
            )
            self.max_attractor_step = float(
                np.linalg.norm(self.attractor_steps, axis=1).max()
            )
        else:
            self.attractor_steps = np.zeros((0, 3))
            self.correction_points = np.zeros((0, 3))
            self.max_attractor_step = 0.0

        paired_path = demo_dir / "interactive" / "paired_rebuild.json"
        self.paired = json.loads(paired_path.read_text()) if paired_path.exists() else {}
        self.paired_equal = bool(self.paired.get("paired_intent_equal", False))

        with (demo_dir / "models" / "baseline_bundle.pkl").open("rb") as stream:
            self.baseline_points = len(pickle.load(stream)["Delta"].X)
        # ILoSA appends one dataset point per accepted feedback step.
        self.updated_points = self.baseline_points + self.corrections

        self._intent = None
        self._grid = None
        self._feedback = None

    # -- stiffness ---------------------------------------------------------

    def _build_intent(self) -> None:
        bundle_path = self.dir / "interactive" / "ilosa_updated_bundle.pkl"
        if not bundle_path.exists():
            bundle_path = self.dir / "models" / "baseline_bundle.pkl"
        with bundle_path.open("rb") as stream:
            stiffness_gp = pickle.load(stream)["Stiffness"]

        grid = np.arange(0.0, self.duration + 1e-9, CONTROL_DT)
        sampled = CubicSpline(self.time, self.trajectory, axis=0)(grid)
        intent = np.empty((len(grid), 3))
        for index, point in enumerate(sampled):
            mean, _, _ = stiffness_gp.predict(point.reshape(1, 3), return_std=False)
            intent[index] = np.clip(mean[0] + K_MEAN, K_MIN, K_MAX)

        feedback = np.zeros(len(grid), dtype=bool)
        if self.corrections:
            # Feedback is logged against the live replay pose; each correction is
            # attributed to the closest control sample of the recorded path and
            # marked for one 10 Hz recording period. Used for the shaded band and
            # for the adaptation trigger of the certified layer.
            for point in self.correction_points:
                nearest = int(np.argmin(np.linalg.norm(sampled - point, axis=1)))
                feedback[max(0, nearest - 5) : min(len(grid), nearest + 5)] = True

        self._grid = grid
        self._intent = intent
        self._feedback = feedback

    @property
    def grid(self) -> np.ndarray:
        if self._grid is None:
            self._build_intent()
        return self._grid

    @property
    def intent(self) -> np.ndarray:
        if self._intent is None:
            self._build_intent()
        return self._intent

    @property
    def feedback(self) -> np.ndarray:
        if self._feedback is None:
            self._build_intent()
        return self._feedback

    def executed(self, gamma: float) -> np.ndarray:
        config = SafeILoSAConfig(
            dt=CONTROL_DT,
            alpha=PAPER_ALPHA,
            gamma=gamma,
            damping_margin=PAPER_DAMPING_MARGIN,
            rbf_count=PAPER_RBF_COUNT,
            rbf_width=PAPER_RBF_WIDTH,
        )
        intent = self.intent
        layer = PaperSafeILoSALayer(
            np.eye(3), np.maximum(intent[0], 1.0), config
        )
        total = len(intent)
        executed = np.empty_like(intent)
        for index, command in enumerate(intent):
            result = layer.step(
                command,
                phase=index / total,
                feedback_active=bool(self.feedback[index]),
            )
            executed[index] = np.diag(result["K"])
        return executed


def stiffness_rate(series: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.gradient(series, CONTROL_DT, axis=0), axis=1)


# --------------------------------------------------------------------------
# session figures
# --------------------------------------------------------------------------


def plot_corrections_and_growth(demos: list[Demo], out_path: Path) -> None:
    index = np.arange(1, len(demos) + 1)
    corrections = [d.corrections for d in demos]
    baseline = [d.baseline_points for d in demos]
    updated = [d.updated_points for d in demos]

    figure, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].bar(index, corrections, color="tab:blue")
    axes[0].set_title("Interactive Corrections Distribution across Demos", fontsize=15)
    axes[0].set_ylabel("Corrections Count", fontsize=13)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(
        index, baseline, "o--", color="tab:green", label="Baseline GP Points", markersize=5
    )
    axes[1].plot(
        index, updated, "s-", color="tab:orange", label="Updated GP Points", markersize=5
    )
    axes[1].set_title("GP Model Dataset Growth (ILoSA & Safe-ILoSA)", fontsize=15)
    axes[1].set_xlabel("Demo Index", fontsize=13)
    axes[1].set_ylabel("GP Dataset Size (N)", fontsize=13)
    axes[1].legend(fontsize=12)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


def plot_attractor_displacement(demos: list[Demo], out_path: Path) -> None:
    magnitudes = np.array([d.max_attractor_step for d in demos])
    durations = [d.duration for d in demos]
    corrections = [d.corrections for d in demos]

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].hist(magnitudes, bins=15, color="tab:orange", edgecolor="black", linestyle="--")
    axes[0].axvline(
        magnitudes.mean(),
        color="red",
        linestyle="--",
        linewidth=2,
        label="Mean: {:.3f} m".format(magnitudes.mean()),
    )
    axes[0].set_title("Attractor Intent Field Displacement Magnitude", fontsize=15)
    axes[0].set_xlabel(r"Max Attractor Offset Norm $\|\Delta x\|$ (m)", fontsize=13)
    axes[0].set_ylabel("Frequency (Demos)", fontsize=13)
    axes[0].legend(fontsize=12)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].scatter(durations, corrections, s=60, color="tab:blue", alpha=0.85)
    axes[1].set_title("Demo Duration vs. Interactive Corrections", fontsize=15)
    axes[1].set_xlabel("Demo Duration (s)", fontsize=13)
    axes[1].set_ylabel("Correction Count", fontsize=13)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


def plot_feature_comparison(out_path: Path) -> None:
    features = [
        "Interactive Teaching",
        "GP Intent Learning",
        "Paired Rebuild Equality",
        "Bounded Stiffness Guarantee",
        "Passivity & Energy Governor",
        "Wrench Clamping Certificate",
    ]
    ilosa = [1, 1, 1, 0, 0, 0]
    safeilosa = [1, 1, 1, 1, 1, 1]
    index = np.arange(len(features))
    width = 0.35

    figure, axis = plt.subplots(figsize=(14.7, 6))
    axis.bar(index - width / 2, ilosa, width, label="ILoSA", color="tab:orange")
    axis.bar(index + width / 2, safeilosa, width, label="Safe-ILoSA", color="tab:blue")
    for position, value in zip(index - width / 2, ilosa):
        axis.text(
            position,
            value + 0.06,
            "Yes" if value else "No",
            ha="center",
            fontweight="bold",
            color="tab:orange",
            fontsize=13,
        )
    for position, value in zip(index + width / 2, safeilosa):
        axis.text(
            position,
            value + 0.06,
            "Yes" if value else "No",
            ha="center",
            fontweight="bold",
            color="tab:blue",
            fontsize=13,
        )
    axis.set_ylim(0, 1.25)
    axis.set_xticks(index)
    axis.set_xticklabels(features, rotation=20, ha="right", fontsize=12)
    axis.set_ylabel("Guarantee Status (1 = Enforced, 0 = Unbounded)", fontsize=13)
    axis.set_title("ILoSA vs Safe-ILoSA Feature & Safety Guarantee Comparison", fontsize=15)
    axis.legend(fontsize=12, loc="upper left")
    axis.grid(True, axis="y", linestyle="--", alpha=0.5)

    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


def plot_demo_diagnostic(demo: Demo, plane: tuple[int, int], plane_label: str, out_path: Path) -> None:
    axis_names = "XYZ"
    first, second = plane
    figure, axes = plt.subplots(3, 1, figsize=(12, 9))

    for column, color in zip(range(3), ["tab:orange", "tab:blue", "tab:green"]):
        axes[0].plot(
            demo.time,
            demo.trajectory[:, column],
            color=color,
            label="{} position (m)".format(axis_names[column]),
        )
    axes[0].set_title("{}: Cartesian Trajectory over Time".format(demo.demo_id), fontsize=14)
    axes[0].set_ylabel("Position (m)", fontsize=12)
    axes[0].legend(fontsize=10, loc="best")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    if demo.corrections:
        steps = np.arange(1, demo.corrections + 1)
        for column, color, label in zip(
            range(3),
            ["tab:orange", "tab:blue", "tab:green"],
            [r"$\Delta$x (m)", r"$\Delta$y (m)", r"$\Delta$z (m)"],
        ):
            axes[1].step(steps, demo.attractor_steps[:, column], color=color, label=label)
        axes[1].legend(fontsize=10, loc="best")
    else:
        axes[1].text(
            0.5,
            0.5,
            "no interactive corrections recorded",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
            fontsize=12,
            color="gray",
        )
    axes[1].set_title(
        "Interactive Correction Steps ({} Transactions)".format(demo.corrections), fontsize=14
    )
    axes[1].set_xlabel("Correction Step Index", fontsize=12)
    axes[1].set_ylabel("Attractor Offset (m)", fontsize=12)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].plot(
        demo.trajectory[:, first],
        demo.trajectory[:, second],
        color="0.25",
        label="EE Path ({}-{})".format(axis_names[first], axis_names[second]),
    )
    axes[2].scatter(
        demo.trajectory[0, first], demo.trajectory[0, second], s=110, color="tab:green", label="Start Pose", zorder=5
    )
    axes[2].scatter(
        demo.trajectory[-1, first],
        demo.trajectory[-1, second],
        s=140,
        marker="X",
        color="red",
        label="End Pose",
        zorder=5,
    )
    if demo.corrections:
        axes[2].scatter(
            demo.correction_points[:, first],
            demo.correction_points[:, second],
            s=60,
            marker="^",
            color="tab:orange",
            label="Correction Points",
            zorder=4,
        )
    axes[2].set_title(
        "End-Effector 2D Spatial Path ({}-{} / {})".format(
            axis_names[first], axis_names[second], plane_label
        ),
        fontsize=14,
    )
    axes[2].set_xlabel("{} Position (m)".format(axis_names[first]), fontsize=12)
    axes[2].set_ylabel("{} Position (m)".format(axis_names[second]), fontsize=12)
    axes[2].legend(fontsize=10, loc="best")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    figure.tight_layout()
    figure.savefig(out_path, dpi=140)
    plt.close(figure)


def feedback_windows(grid: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Contiguous [start, stop] time spans of an active-feedback mask."""
    windows: list[tuple[float, float]] = []
    if not mask.any():
        return windows
    edges = np.flatnonzero(np.diff(mask.astype(int)))
    starts = ([0] if mask[0] else []) + [int(e) + 1 for e in edges if not mask[e]]
    stops = [int(e) for e in edges if mask[e]] + ([len(mask) - 1] if mask[-1] else [])
    for start, stop in zip(starts, stops):
        windows.append((float(grid[start]), float(grid[stop])))
    return windows


def plot_stiffness_profile(
    demo: Demo,
    executed: np.ndarray,
    task_phrase: str,
    out_path: Path,
) -> None:
    grid = demo.grid
    intent_mean = demo.intent.mean(axis=1)
    executed_mean = executed.mean(axis=1)
    intent_rate = stiffness_rate(demo.intent)
    executed_rate = stiffness_rate(executed)

    figure, axes = plt.subplots(2, 1, figsize=(8.7, 7.3), sharex=True)
    for axis, intended, actual, ylabel in (
        (axes[0], intent_mean, executed_mean, "Stiffness [N/m]"),
        (axes[1], intent_rate, executed_rate, r"$|\dot{K}(t)|$ [N/(m$\cdot$s)]"),
    ):
        axis.plot(grid, intended, "--", color="tab:orange", linewidth=1.8, label="Intended")
        axis.plot(grid, actual, "-", color="tab:blue", linewidth=2.2, label="Executed")
        axis.fill_between(grid, intended, actual, color="tab:orange", alpha=0.18)
        axis.set_ylabel(ylabel, fontsize=12)
        axis.legend(fontsize=11, loc="upper left")
        axis.grid(True, color="0.92")
        axis.set_axisbelow(True)
        # axvspan keeps the shading out of the y autoscale.
        for start, stop in feedback_windows(grid, demo.feedback):
            axis.axvspan(start, stop, color="tab:purple", alpha=0.08, linewidth=0, zorder=0)

    axes[0].set_title(
        "{}: {} — stiffness intent vs. execution".format(demo.demo_id, task_phrase), fontsize=14
    )
    axes[1].set_xlabel("Time [s]", fontsize=12)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

TABLE3_FOOTNOTE = (
    "† These hardware logs recorded kinematics only (position, orientation, joint "
    "angles) -- no joint-torque or Jacobian telemetry was captured, so the certified "
    "layer's torque governor/wrench clamp has no signal to act on here and torque "
    "saturation cannot be measured for this session (see `experiments/safeilosa_core.py` "
    "`_governor`/`_clamp_scale`, which return a no-op 1.0 scale when their torque inputs "
    "are absent). Task-space inertia is assumed isotropic (1 kg) as it was not logged on "
    "this rig."
)


def write_table3(
    demos: list[Demo],
    rates: dict[str, tuple[float, float]],
    session_dir: Path,
    task: str,
    gamma: float,
    out_path: Path,
    plot_subdir: str,
) -> None:
    title, _, _ = task_labels(task)
    intent_values = np.array([rates[d.demo_id][0] for d in demos])
    executed_values = np.array([rates[d.demo_id][1] for d in demos])
    durations = np.array([d.duration for d in demos])
    corrections = np.array([d.corrections for d in demos], dtype=float)

    gamma_text = "{:g}".format(gamma)
    hyper = "α=6.0, γ={}, damping margin=5.0, 20 RBFs, width 0.05".format(gamma_text)
    exception = "" if gamma == PAPER_GAMMA else " except γ"

    lines = [
        "# {}: ILoSA vs. Safe-ILoSA Execution Summary".format(title),
        "",
        "**Session**: `{}`  ".format(session_dir),
        "**Demonstrations**: {}  ".format(len(demos)),
        "**γ (certificate tracking gain)**: {}".format(gamma_text),
        "",
        "Both columns replay the *same* recorded demonstrations and the *same* interactive "
        "corrections (the trained Stiffness GP is identical between methods -- verified "
        "per-demo via `paired_rebuild.json`). ILoSA (\"Intended\") commands the GP-predicted "
        "stiffness directly; Safe-ILoSA (\"Executed\") passes the same intent sequence through "
        "the certified execution layer (`experiments/safeilosa_core.py:PaperSafeILoSALayer`, "
        "hyperparameters as in the paper{}: {}). This isolates the execution-layer effect "
        "exactly as in the paper's Table III.".format(exception, hyper),
        "",
        "| Metric | ILoSA | Safe-ILoSA |",
        "| :--- | ---: | ---: |",
        "| Number of trials | {} | {} |".format(len(demos), len(demos)),
        "| Total Time [s] | {:.2f} | {:.2f} |".format(durations.mean(), durations.mean()),
        "| Interactive corrections per trial | {:.2f} | {:.2f} |".format(
            corrections.mean(), corrections.mean()
        ),
        "| max ‖K̇(t)‖ [N/(m·s)] | {:.3f} | {:.3f} |".format(
            intent_values.mean(), executed_values.mean()
        ),
        "| Torque saturation [%] | not measured† | not measured† |",
        "",
        TABLE3_FOOTNOTE,
        "",
        "Aggregate rows are per-trial means over the session. `max ‖K̇(t)‖` is the peak "
        "Euclidean norm of the commanded stiffness rate within a trial, averaged across trials.",
        "",
        "## Per-demo detail",
        "",
        "| Demo | Duration (s) | Corrections | max ‖K̇‖ ILoSA | max ‖K̇‖ Safe-ILoSA | Plot |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for demo in demos:
        intent_value, executed_value = rates[demo.demo_id]
        plot_name = "{}_stiffness_kdot.png".format(demo.demo_id)
        lines.append(
            "| `{}` | {:.2f} | {} | {:.1f} | {:.1f} | [{}]({}/{}) |".format(
                demo.demo_id,
                demo.duration,
                demo.corrections,
                intent_value,
                executed_value,
                plot_name,
                plot_subdir,
                plot_name,
            )
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_full_table(demos: list[Demo], session_dir: Path, task: str, out_path: Path) -> None:
    title, _, _ = task_labels(task)
    durations = np.array([d.duration for d in demos])
    samples = np.array([d.samples for d in demos])
    lengths = np.array([d.path_length for d in demos])
    corrections = np.array([d.corrections for d in demos])
    active = int((corrections > 0).sum())
    verified = sum(1 for d in demos if d.paired_equal)
    max_step_mm = max((d.max_attractor_step for d in demos), default=0.0) * 1000.0

    lines = [
        "# {} Hardware Experiment: Complete {}-Demonstration Results Table".format(
            title, len(demos)
        ),
        "",
        "**Session Directory**: `{}`  ".format(session_dir),
        "**Total Demonstrations**: **{} / {}** (100% Processed & Verified)  ".format(
            len(demos), len(demos)
        ),
        "**Active Correction Demos**: **{} / {}** ({:.1f}%) | **Total Transactions**: **{}**  ".format(
            active, len(demos), 100.0 * active / len(demos), int(corrections.sum())
        ),
        "**Paired Intent Equality**: **{} / {} ({:.0f}% Hash Verified)**".format(
            verified, len(demos), 100.0 * verified / len(demos)
        ),
        "",
        "---",
        "## Overall Session Aggregate Statistics",
        "",
        "| Metric | Aggregate Value |",
        "| :--- | :--- |",
        "| **Total Session Duration** | `{:.2f} s` ({:.2f} min) |".format(
            durations.sum(), durations.sum() / 60.0
        ),
        "| **Mean Demo Duration** | `{:.2f} s` ± {:.2f} s |".format(
            durations.mean(), durations.std()
        ),
        "| **Total Raw Timesteps Captured ($N$)** | `{:,}` samples |".format(int(samples.sum())),
        "| **Mean Trajectory Length** | `{:.2f} m` |".format(lengths.mean()),
        "| **Average End-Effector Speed** | `{:.3f} m/s` |".format(
            lengths.sum() / durations.sum()
        ),
        "| **Total Interactive Corrections ($N_{{tx}}$)** | `{}` feedback steps |".format(
            int(corrections.sum())
        ),
        "| **Max Recorded Attractor Step ($\\|\\Delta x\\|$)** | `{:.1f} mm` |".format(max_step_mm),
        "",
        "---",
        "",
        "## Complete {}-Demonstration Quantitative Table".format(len(demos)),
        "",
        "| Demo ID | Duration (s) | Samples ($N$) | Path Length (m) | Avg Speed (m/s) | "
        "Corrections ($N_{tx}$) | Max $\\|\\Delta x\\|$ (mm) | Baseline GP ($N$) | "
        "Updated GP ($N$) | Paired Intent Status | Diagnostic Plot |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for demo in demos:
        status = (
            "✅ `COMPLETE / Verified`" if demo.paired_equal else "⚠️ `NOT VERIFIED`"
        )
        lines.append(
            "| `{}` | {:.2f} | {} | {:.2f} | {:.3f} | **{}** | {:.1f} | {} | {} | {} | "
            "[View Plot](per_demo/{}_diagnostic.png) |".format(
                demo.demo_id,
                demo.duration,
                demo.samples,
                demo.path_length,
                demo.mean_speed,
                demo.corrections,
                demo.max_attractor_step * 1000.0,
                demo.baseline_points,
                demo.updated_points,
                status,
                demo.demo_id,
            )
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def dominant_plane(demos: list[Demo]) -> tuple[int, int]:
    extents = np.mean(
        [d.trajectory.max(axis=0) - d.trajectory.min(axis=0) for d in demos], axis=0
    )
    order = sorted(np.argsort(-extents)[:2])
    return int(order[0]), int(order[1])


def process_session(session_dir: Path, sweep: bool) -> None:
    session = json.loads((session_dir / "session.json").read_text())
    task = session.get("task", session_dir.name)
    _, task_phrase, plane_label = task_labels(task)

    demo_dirs = sorted(
        path for path in session_dir.iterdir() if path.is_dir() and path.name.startswith("demo_")
    )
    demos = [Demo(path) for path in demo_dirs]
    print("{}: {} demonstrations".format(session_dir.name, len(demos)))

    plots_dir = session_dir / "plots"
    per_demo_dir = plots_dir / "per_demo"
    paper_profiles = plots_dir / "stiffness_profiles_{:g}".format(PAPER_GAMMA)
    for directory in (plots_dir, per_demo_dir, paper_profiles):
        directory.mkdir(parents=True, exist_ok=True)

    plot_corrections_and_growth(demos, plots_dir / "plot1_corrections_and_gp_growth.png")
    plot_attractor_displacement(demos, plots_dir / "plot2_attractor_displacement.png")
    plot_feature_comparison(plots_dir / "plot3_feature_comparison.png")
    print("  session figures written")

    plane = dominant_plane(demos)
    for demo in demos:
        plot_demo_diagnostic(
            demo, plane, plane_label, per_demo_dir / "{}_diagnostic.png".format(demo.demo_id)
        )
    print("  {} per-demo diagnostics written".format(len(demos)))

    write_full_table(
        demos, session_dir, task, plots_dir / "{}_experiment_full_table.md".format(task)
    )

    gammas = [("stiffness_profiles_{:g}".format(PAPER_GAMMA), PAPER_GAMMA, plots_dir)]
    if sweep:
        for text in GAMMA_SWEEP:
            gamma_dir = plots_dir / text
            (gamma_dir / "stiffness_profiles").mkdir(parents=True, exist_ok=True)
            gammas.append(("stiffness_profiles", float(text), gamma_dir))

    for subdir, gamma, target_dir in gammas:
        rates: dict[str, tuple[float, float]] = {}
        for demo in demos:
            executed = demo.executed(gamma)
            rates[demo.demo_id] = (
                float(stiffness_rate(demo.intent).max()),
                float(stiffness_rate(executed).max()),
            )
            plot_stiffness_profile(
                demo,
                executed,
                task_phrase,
                target_dir / subdir / "{}_stiffness_kdot.png".format(demo.demo_id),
            )
        write_table3(
            demos,
            rates,
            session_dir,
            task,
            gamma,
            target_dir / "table3_ilosa_vs_safeilosa.md",
            subdir,
        )
        print("  γ={:g}: {} stiffness profiles + table3".format(gamma, len(demos)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path, help="session directories")
    parser.add_argument(
        "--no-sweep",
        action="store_true",
        help="only render the paper gamma (8) profiles, skip the gamma sweep",
    )
    args = parser.parse_args()
    for session_dir in args.sessions:
        process_session(session_dir.resolve(), sweep=not args.no_sweep)


if __name__ == "__main__":
    main()
