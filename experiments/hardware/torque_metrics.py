#!/usr/bin/env python3
"""Torque-saturation and certificate-violation metrics for Table III.

The paper's Table III currently carries the footnote that torque saturation
and certificate-violation rate "are not reported here" because the hardware
logs held kinematics only.  With ``/certified_torque_state`` recorded, the two
missing columns become computable, and this script computes them.

Method.  Exactly as ``session_plots.py`` already does for the stiffness-rate
column, each demonstration is replayed through both execution layers with
identical learned intent.  The recorded Jacobian, pose error, task velocity
and torque bias come from the real run; the counterfactual is the stiffness
and damping the two layers would have commanded:

* **ILoSA** executes the learned intent directly, ``K = K_s(x)``, with the
  double-critical damping the Franka Cartesian impedance controller uses,
  ``D = 2*sqrt(K)``.  It applies no governor, so nothing bounds the resulting
  joint torque.
* **Safe-ILoSA** runs ``PaperSafeILoSALayer`` with the torque governor and the
  wrench clamp *enabled*, which requires the Jacobian, the torque bias and the
  joint torque limits -- the three quantities the previous sessions lacked.
  This is the first time the replay exercises ``beta`` at all: without those
  arguments ``_governor`` returns 1.0 unconditionally and the governor is a
  no-op.

Reported per arm:

``max_stiffness_rate``      max ||K_dot(t)|| [N/(m s)], the existing column.
``torque_saturation_rate``  fraction of control steps with any joint at or
                            over its limit.
``certificate_violation_rate``
                            fraction of steps where the Kronander-Billard
                            residual ``K_dot + alpha*D_dot - 2*alpha*K`` has a
                            positive eigenvalue.
``peak_torque_utilisation`` max over t and joints of |tau_i| / tau_limit_i.

Usage:

    python3 experiments/hardware/torque_metrics.py \\
        --session /path/to/hardware_runs/2026-09-10_box_pushing \\
        --gamma 1.5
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

from experiments.hardware.session_plots import (  # noqa: E402
    CONTROL_DT,
    PAPER_ALPHA,
    PAPER_DAMPING_MARGIN,
    PAPER_RBF_COUNT,
    PAPER_RBF_WIDTH,
)
from experiments.safeilosa_core import (  # noqa: E402
    PaperSafeILoSALayer,
    SafeILoSAConfig,
)

# A residual is a violation only if it is positive by more than the noise of
# the eigenvalue computation; the certificate is an inequality, so exact zero
# is feasible and must not be counted.
CERTIFICATE_TOLERANCE = 1e-9


# --------------------------------------------------------------------------
# loading and time alignment
# --------------------------------------------------------------------------


def _torque_source(demo_dir: Path) -> Path | None:
    """Prefer the execution pass, fall back to the demonstration recording.

    The governor acts during ``Interactive_Control``, so ``execution_torque``
    is the right window when it exists.  A demonstration-only capture still
    carries a valid Jacobian and bias and is used rather than skipping.
    """
    execution = demo_dir / "interactive" / "execution_torque.npz"
    if execution.exists():
        return execution
    raw = demo_dir / "raw_demo.npz"
    if raw.exists():
        with np.load(raw, allow_pickle=False) as archive:
            if "torque_jacobian" in archive.files:
                return raw
    return None


class TorqueTrace:
    """Recorded torque telemetry resampled onto the replay control grid."""

    def __init__(self, demo_dir: Path, grid: np.ndarray, time_origin: float):
        path = _torque_source(demo_dir)
        if path is None:
            raise FileNotFoundError(
                "no torque telemetry for {}; this demonstration predates the "
                "/certified_torque_state recorder".format(demo_dir.name)
            )
        self.source = path
        with np.load(path, allow_pickle=False) as archive:
            stamps = archive["torque_time_monotonic_s"] - time_origin
            self.tau_limit = np.asarray(archive["torque_tau_limit_nm"], dtype=float)
            jacobian = archive["torque_jacobian"]
            tau_bias = archive["torque_tau_bias"]
            error = archive["torque_cartesian_error"]
            velocity = archive["torque_cartesian_velocity"]
            rate_saturated = archive["torque_rate_saturated"]
            limit_saturated = archive["torque_limit_saturated"]

        # Smooth quantities are interpolated onto the grid; the saturation
        # flags are 1 ms events, so they are aggregated over each grid cell by
        # max rather than sampled, which would drop nearly all of them.
        self.grid = grid
        self.jacobian = _interpolate(stamps, jacobian, grid)[:, :3, :]
        self.torque_bias = _interpolate(stamps, tau_bias, grid)
        self.task_error = _interpolate(stamps, error, grid)[:, :3]
        self.velocity = _interpolate(stamps, velocity, grid)[:, :3]
        self.measured_rate_saturation = _bin_max(stamps, rate_saturated, grid)
        self.measured_limit_saturation = _bin_max(stamps, limit_saturated, grid)
        self.coverage = float(
            np.mean((grid >= stamps[0]) & (grid <= stamps[-1]))
        )


def _interpolate(stamps: np.ndarray, values: np.ndarray, grid: np.ndarray):
    """Linear interpolation onto ``grid``, held constant outside the range."""
    values = np.asarray(values, dtype=float)
    flat = values.reshape(len(values), -1)
    clipped = np.clip(grid, stamps[0], stamps[-1])
    resampled = np.empty((len(grid), flat.shape[1]), dtype=float)
    for column in range(flat.shape[1]):
        resampled[:, column] = np.interp(clipped, stamps, flat[:, column])
    return resampled.reshape((len(grid),) + values.shape[1:])


def _bin_max(stamps: np.ndarray, flags: np.ndarray, grid: np.ndarray):
    """Max of ``flags`` within each grid cell, so no 1 ms event is aliased out."""
    edges = np.concatenate(
        (grid - 0.5 * CONTROL_DT, [grid[-1] + 0.5 * CONTROL_DT])
    )
    index = np.clip(np.searchsorted(edges, stamps) - 1, 0, len(grid) - 1)
    out = np.zeros(len(grid), dtype=float)
    np.maximum.at(out, index, np.asarray(flags, dtype=float))
    return out


# --------------------------------------------------------------------------
# the two execution layers
# --------------------------------------------------------------------------


def joint_torque(jacobian, stiffness, damping, error, velocity, bias, scale=1.0):
    """Commanded joint torque for one control step.

    Mirrors the controller: ``tau = J^T (-K e - D v) + tau_bias``, with the
    Cartesian term scaled by the wrench clamp when one is active.
    """
    wrench = -(stiffness @ error) - (damping @ velocity)
    return jacobian.T @ (scale * wrench) + bias


def certificate_residual(K_dot, D_dot, K, alpha):
    """Largest eigenvalue of ``K_dot + alpha*D_dot - 2*alpha*K``."""
    residual = K_dot + alpha * D_dot - 2.0 * alpha * K
    return float(np.max(np.linalg.eigvalsh(0.5 * (residual + residual.T))))


def replay_ilosa(intent, trace, alpha):
    """ILoSA's uncertified execution: K is the learned intent, D = 2*sqrt(K)."""
    steps = len(intent)
    stiffness = np.array([np.diag(row) for row in intent])
    damping = np.array([np.diag(2.0 * np.sqrt(np.maximum(row, 0.0))) for row in intent])
    K_dot = np.gradient(stiffness, CONTROL_DT, axis=0)
    D_dot = np.gradient(damping, CONTROL_DT, axis=0)

    torque = np.empty((steps, 7))
    residual = np.empty(steps)
    for index in range(steps):
        torque[index] = joint_torque(
            trace.jacobian[index],
            stiffness[index],
            damping[index],
            trace.task_error[index],
            trace.velocity[index],
            trace.torque_bias[index],
        )
        residual[index] = certificate_residual(
            K_dot[index], D_dot[index], stiffness[index], alpha
        )
    return {
        "stiffness_diag": intent,
        "joint_torque": torque,
        "certificate_residual": residual,
        "beta": np.ones(steps),
        "wrench_clamp_scale": np.ones(steps),
    }


def replay_safeilosa(intent, feedback, trace, gamma):
    """Safe-ILoSA with the torque governor and wrench clamp actually engaged."""
    config = SafeILoSAConfig(
        dt=CONTROL_DT,
        alpha=PAPER_ALPHA,
        gamma=gamma,
        damping_margin=PAPER_DAMPING_MARGIN,
        rbf_count=PAPER_RBF_COUNT,
        rbf_width=PAPER_RBF_WIDTH,
    )
    layer = PaperSafeILoSALayer(np.eye(3), np.maximum(intent[0], 1.0), config)
    steps = len(intent)
    stiffness_diag = np.empty_like(intent)
    torque = np.empty((steps, 7))
    residual = np.empty(steps)
    beta = np.empty(steps)
    clamp = np.empty(steps)

    for index, command in enumerate(intent):
        result = layer.step(
            command,
            phase=index / steps,
            feedback_active=bool(feedback[index]),
            task_error=trace.task_error[index],
            velocity=trace.velocity[index],
            jacobian=trace.jacobian[index],
            torque_bias=trace.torque_bias[index],
            torque_limits=trace.tau_limit,
        )
        stiffness_diag[index] = np.diag(result["K"])
        beta[index] = result["beta"]
        clamp[index] = result["wrench_clamp_scale"]
        torque[index] = joint_torque(
            trace.jacobian[index],
            result["K"],
            result["D"],
            trace.task_error[index],
            trace.velocity[index],
            trace.torque_bias[index],
            scale=result["wrench_clamp_scale"] * result["energy_scale"],
        )
        residual[index] = result["diagnostics"]["certificate_stiffness_residual"]

    return {
        "stiffness_diag": stiffness_diag,
        "joint_torque": torque,
        "certificate_residual": residual,
        "beta": beta,
        "wrench_clamp_scale": clamp,
    }


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def summarize(arm: dict, tau_limit: np.ndarray) -> dict:
    utilisation = np.abs(arm["joint_torque"]) / tau_limit
    peak_per_step = np.max(utilisation, axis=1)
    rate = np.linalg.norm(
        np.gradient(arm["stiffness_diag"], CONTROL_DT, axis=0), axis=1
    )
    return {
        "max_stiffness_rate": float(np.max(rate)),
        "torque_saturation_rate": float(np.mean(peak_per_step >= 1.0)),
        "peak_torque_utilisation": float(np.max(peak_per_step)),
        "mean_torque_utilisation": float(np.mean(peak_per_step)),
        "certificate_violation_rate": float(
            np.mean(arm["certificate_residual"] > CERTIFICATE_TOLERANCE)
        ),
        "max_certificate_residual": float(np.max(arm["certificate_residual"])),
        "minimum_beta": float(np.min(arm["beta"])),
        "mean_beta": float(np.mean(arm["beta"])),
        "minimum_wrench_clamp_scale": float(np.min(arm["wrench_clamp_scale"])),
    }


def analyze_demo(demo_dir: Path, gamma: float) -> dict:
    from experiments.hardware.session_plots import Demo

    demo = Demo(demo_dir)
    with np.load(demo_dir / "raw_demo.npz", allow_pickle=False) as archive:
        time_origin = float(archive["time_monotonic_s"][0])
    trace = TorqueTrace(demo_dir, demo.grid, time_origin)
    ilosa = replay_ilosa(demo.intent, trace, PAPER_ALPHA)
    safe = replay_safeilosa(demo.intent, demo.feedback, trace, gamma)
    return {
        "demo_id": demo.demo_id,
        "torque_source": trace.source.name,
        "grid_coverage": trace.coverage,
        "corrections": demo.corrections,
        "measured_rate_saturation_rate": float(
            np.mean(trace.measured_rate_saturation > 0.5)
        ),
        "measured_limit_saturation_rate": float(
            np.mean(trace.measured_limit_saturation > 0.5)
        ),
        "ILoSA": summarize(ilosa, trace.tau_limit),
        "Safe-ILoSA": summarize(safe, trace.tau_limit),
    }


METRIC_LABELS = (
    ("max_stiffness_rate", "max ||K_dot|| [N/(m s)]"),
    ("torque_saturation_rate", "torque saturation rate"),
    ("peak_torque_utilisation", "peak |tau|/tau_limit"),
    ("certificate_violation_rate", "certificate violation rate"),
)


def aggregate(results: list[dict]) -> dict:
    summary = {}
    for arm in ("ILoSA", "Safe-ILoSA"):
        summary[arm] = {}
        for key, _ in METRIC_LABELS:
            values = np.array([result[arm][key] for result in results], dtype=float)
            summary[arm][key] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "max": float(values.max()),
            }
    return summary


def render_table(summary: dict, results: list[dict], task: str) -> str:
    lines = [
        "# Torque metrics for {} (N = {} demonstrations)".format(task, len(results)),
        "",
        "Replayed with identical learned intent; the torque governor and the",
        "wrench clamp are active on the Safe-ILoSA arm, driven by the recorded",
        "Jacobian, pose error, task velocity and torque bias.",
        "",
        "| Metric | ILoSA | Safe-ILoSA |",
        "| --- | --- | --- |",
    ]
    for key, label in METRIC_LABELS:
        left = summary["ILoSA"][key]
        right = summary["Safe-ILoSA"][key]
        lines.append(
            "| {} | {:.4g} ± {:.4g} | {:.4g} ± {:.4g} |".format(
                label, left["mean"], left["std"], right["mean"], right["std"]
            )
        )
    measured = np.array(
        [result["measured_limit_saturation_rate"] for result in results]
    )
    lines += [
        "",
        "Measured on the rig during the recorded run (not a replay): "
        "limit-saturation rate {:.4g}, rate-limiter engagement {:.4g}.".format(
            float(measured.mean()),
            float(
                np.mean(
                    [result["measured_rate_saturation_rate"] for result in results]
                )
            ),
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.5,
        help="certificate gain; Table III uses 1.5",
    )
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args()

    session = arguments.session.resolve()
    # Some collected sessions predate session.json; fall back to the directory
    # name rather than refusing to report on them.
    session_file = session / "session.json"
    task = (
        json.loads(session_file.read_text()).get("task", session.name)
        if session_file.exists()
        else session.name
    )
    demo_dirs = sorted(
        path
        for path in session.iterdir()
        if path.is_dir() and (path / "raw_demo.npz").exists()
    )
    if not demo_dirs:
        raise SystemExit("no demonstrations in {}".format(session))

    results = []
    skipped = []
    for demo_dir in demo_dirs:
        try:
            results.append(analyze_demo(demo_dir, arguments.gamma))
        except FileNotFoundError as error:
            skipped.append((demo_dir.name, str(error)))
    if not results:
        raise SystemExit(
            "no demonstration in this session carries torque telemetry. "
            "Re-collect with the rebuilt controller; see the package README."
        )
    if skipped:
        print("skipped {} demonstrations without torque telemetry".format(len(skipped)))

    summary = aggregate(results)
    out_dir = arguments.output or (session / "plots" / "torque_metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "torque_metrics.json").write_text(
        json.dumps(
            {
                "task": task,
                "gamma": arguments.gamma,
                "demonstrations": len(results),
                "skipped": skipped,
                "summary": summary,
                "per_demo": results,
            },
            indent=2,
            sort_keys=True,
        )
    )
    table = render_table(summary, results, task)
    (out_dir / "torque_metrics.md").write_text(table)
    print(table)
    print("written to {}".format(out_dir))


if __name__ == "__main__":
    main()
