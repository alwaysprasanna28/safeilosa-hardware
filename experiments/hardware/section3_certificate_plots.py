#!/usr/bin/env python3
"""Section III certificate-verification plots for recorded hardware sessions.

``session_plots.py`` already replays every hardware session through
``experiments/safeilosa_core.py:PaperSafeILoSALayer`` to compare intended vs.
executed stiffness, but it only keeps ``diag(K)`` and discards the layer's
per-step certificate diagnostics. This script drives the *same* layer over
the *same* recorded demonstrations (no change to ``session_plots.py`` or
``safeilosa_core.py``) and plots the quantities that ``docs/section-III-full.md``
actually makes claims about:

* **Floor (Eq. 8/12, Lemma 1).** ``lambda_min(K(t)) >= k_min`` for every t.
* **Certificate (Eq. 13, Lemma 1).** ``dot K + alpha*dot D - 2*alpha*K <= 0``
  (strictly, with margin ``alpha*(2*k_min - bar_d1)``).
* **Damping slack (Eq. 6).** ``D - alpha*H >- 0`` (the margin that makes the
  certificate floor unconditional).
* **Intent-tracking bias (Prop. 2).** ``||K_s(x) - K(t)||_F``, the persistent
  gap between commanded intent and certified execution described in
  Sec. III-D/E.
* **The alpha-sweep trade-off (Sec. III-C, "Fig. 4").** increasing alpha
  deepens the certificate margin at the cost of a higher certified stiffness
  rate.

Outputs, written next to the existing ``plots/`` directory of each session:

    plots/section3_certificate/per_demo/demo_XXXX_certificate.png
    plots/section3_certificate/session_certificate_summary.png
    plots/section3_certificate/certificate_verification.md
    plots/section3_alpha_sweep/alpha_sweep_tradeoff.png
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hardware.session_plots import (  # noqa: E402
    CONTROL_DT,
    PAPER_ALPHA,
    PAPER_DAMPING_MARGIN,
    PAPER_GAMMA,
    PAPER_RBF_COUNT,
    PAPER_RBF_WIDTH,
    Demo,
    feedback_windows,
    task_labels,
)
from experiments.safeilosa_core import (  # noqa: E402
    PaperSafeILoSALayer,
    SafeILoSAConfig,
)

# Sec. III-C, point 4: "the trade-off traced by the alpha-sweep in Fig. 4."
ALPHA_SWEEP = (1.0, 2.0, 3.0, 6.0, 9.0, 12.0, 18.0, 24.0, 36.0)


# --------------------------------------------------------------------------
# certificate trace
# --------------------------------------------------------------------------


@dataclass
class DemoCertificateTrace:
    """Per-step Section III diagnostics for one demo, one (alpha, gamma)."""

    demo_id: str
    t: np.ndarray
    feedback: np.ndarray
    min_eig_K: np.ndarray
    max_eig_K: np.ndarray
    certificate_residual: np.ndarray
    damping_margin_eig: np.ndarray
    bias_fro: np.ndarray
    kdot_fro: np.ndarray
    k_min: float
    damping_margin_floor: float
    corrections: int
    duration: float


def certificate_trace(demo: Demo, alpha: float, gamma: float) -> DemoCertificateTrace:
    """Replay ``demo`` through PaperSafeILoSALayer, keeping its diagnostics.

    Mirrors ``Demo.executed()`` in ``session_plots.py`` exactly (same intent
    sequence, same feedback mask, same layer construction) but records the
    certificate-relevant diagnostics that ``executed()`` throws away.
    """
    config = SafeILoSAConfig(
        dt=CONTROL_DT,
        alpha=alpha,
        gamma=gamma,
        damping_margin=PAPER_DAMPING_MARGIN,
        rbf_count=PAPER_RBF_COUNT,
        rbf_width=PAPER_RBF_WIDTH,
    )
    intent = demo.intent
    layer = PaperSafeILoSALayer(np.eye(3), np.maximum(intent[0], 1.0), config)
    total = len(intent)

    min_eig = np.empty(total)
    max_eig = np.empty(total)
    residual = np.empty(total)
    damping_margin = np.empty(total)
    bias = np.empty(total)
    kdot = np.empty(total)

    for index, command in enumerate(intent):
        result = layer.step(
            command,
            phase=index / total,
            feedback_active=bool(demo.feedback[index]),
        )
        diagnostics = result["diagnostics"]
        min_eig[index] = diagnostics["minimum_stiffness_eigenvalue"]
        max_eig[index] = diagnostics["maximum_stiffness_eigenvalue"]
        residual[index] = diagnostics["certificate_stiffness_residual"]
        damping_margin[index] = diagnostics["damping_margin_eigenvalue"]
        bias[index] = diagnostics["intent_execution_error_fro"]
        kdot[index] = float(np.linalg.norm(result["sampled_K_dot"], ord="fro"))

    return DemoCertificateTrace(
        demo_id=demo.demo_id,
        t=demo.grid,
        feedback=demo.feedback,
        min_eig_K=min_eig,
        max_eig_K=max_eig,
        certificate_residual=residual,
        damping_margin_eig=damping_margin,
        bias_fro=bias,
        kdot_fro=kdot,
        k_min=config.min_stiffness,
        damping_margin_floor=config.damping_margin,
        corrections=demo.corrections,
        duration=demo.duration,
    )


# --------------------------------------------------------------------------
# per-demo figure
# --------------------------------------------------------------------------


def plot_demo_certificate(
    trace: DemoCertificateTrace, task_phrase: str, out_path: Path
) -> None:
    t = trace.t
    figure, axes = plt.subplots(4, 1, figsize=(9, 12.5), sharex=True)

    axes[0].plot(t, trace.min_eig_K, color="tab:blue", linewidth=1.8, label=r"$\lambda_{\min}(K(t))$")
    axes[0].axhline(trace.k_min, color="tab:red", linestyle="--", linewidth=1.5, label=r"$k_{\min}$ floor")
    axes[0].set_ylabel("Stiffness eigenvalue [N/m]", fontsize=11)
    axes[0].set_title(
        "{}: {} — floor $K(t)\\succeq k_{{\\min}} I$ (Eq. 8/12)".format(trace.demo_id, task_phrase),
        fontsize=13,
    )
    axes[0].legend(fontsize=9, loc="upper right")

    axes[1].plot(t, trace.certificate_residual, color="tab:purple", linewidth=1.6)
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_ylabel(r"$\lambda_{\max}(\dot K+\alpha\dot D-2\alpha K)$", fontsize=11)
    axes[1].set_title("Stability certificate, Eq. (13) — must stay $\\leq 0$", fontsize=13)

    axes[2].plot(t, trace.damping_margin_eig, color="tab:green", linewidth=1.6)
    axes[2].axhline(0.0, color="black", linewidth=1.0)
    axes[2].axhline(
        trace.damping_margin_floor,
        color="tab:green",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label="configured margin",
    )
    axes[2].set_ylabel(r"$\lambda_{\min}(D-\alpha H)$", fontsize=11)
    axes[2].set_title("Damping slack, Eq. (6) — must stay $> 0$", fontsize=13)
    axes[2].legend(fontsize=9, loc="upper right")

    axes[3].plot(t, trace.bias_fro, color="tab:orange", linewidth=1.6)
    axes[3].set_ylabel(r"$\|K_s(x)-K(t)\|_F$ [N/m]", fontsize=11)
    axes[3].set_xlabel("Time [s]", fontsize=11)
    axes[3].set_title("Intent-tracking bias, Prop. 2", fontsize=13)

    for axis in axes:
        axis.grid(True, color="0.92")
        axis.set_axisbelow(True)
        for start, stop in feedback_windows(t, trace.feedback):
            axis.axvspan(start, stop, color="tab:purple", alpha=0.08, linewidth=0, zorder=0)

    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


# --------------------------------------------------------------------------
# session summary figure
# --------------------------------------------------------------------------


def plot_session_certificate_summary(
    traces: list[DemoCertificateTrace], task_title: str, out_path: Path
) -> None:
    all_min_eig = np.concatenate([tr.min_eig_K for tr in traces])
    all_residual = np.concatenate([tr.certificate_residual for tr in traces])
    all_damping_margin = np.concatenate([tr.damping_margin_eig for tr in traces])
    corrections = np.array([tr.corrections for tr in traces])
    mean_bias = np.array([tr.bias_fro.mean() for tr in traces])
    k_min = traces[0].k_min

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].hist(all_min_eig, bins=40, color="tab:blue", edgecolor="black")
    axes[0, 0].axvline(k_min, color="tab:red", linestyle="--", linewidth=2, label=r"$k_{{\min}}$={:g}".format(k_min))
    axes[0, 0].set_title(
        "Floor across {} demos ({} samples)".format(len(traces), all_min_eig.size), fontsize=13
    )
    axes[0, 0].set_xlabel(r"$\lambda_{\min}(K(t))$ [N/m]", fontsize=11)
    axes[0, 0].legend(fontsize=10)

    axes[0, 1].hist(all_residual, bins=40, color="tab:purple", edgecolor="black")
    axes[0, 1].axvline(0.0, color="black", linewidth=2)
    axes[0, 1].set_title("Certificate residual across session (all $\\leq 0$ required)", fontsize=13)
    axes[0, 1].set_xlabel(r"$\lambda_{\max}(\dot K+\alpha\dot D-2\alpha K)$", fontsize=11)

    axes[1, 0].hist(all_damping_margin, bins=40, color="tab:green", edgecolor="black")
    axes[1, 0].axvline(0.0, color="black", linewidth=2)
    axes[1, 0].set_title("Damping slack margin across session (all $> 0$ required)", fontsize=13)
    axes[1, 0].set_xlabel(r"$\lambda_{\min}(D-\alpha H)$", fontsize=11)

    axes[1, 1].scatter(corrections, mean_bias, color="tab:orange", s=60, alpha=0.85)
    axes[1, 1].set_title("Prop. 2 bias vs. interactive corrections per demo", fontsize=13)
    axes[1, 1].set_xlabel("Corrections per demo", fontsize=11)
    axes[1, 1].set_ylabel(r"mean $\|K_s-K\|_F$ [N/m]", fontsize=11)
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.grid(True, linestyle="--", alpha=0.4)
        axis.set_ylabel("Sample count", fontsize=11)

    figure.suptitle("{}: Section III certificate verification".format(task_title), fontsize=15)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


# --------------------------------------------------------------------------
# alpha-sweep figure ("Fig. 4" trade-off)
# --------------------------------------------------------------------------


def plot_alpha_sweep(demo: Demo, task_title: str, out_path: Path) -> None:
    """Reproduce the Sec. III-C, point 4 trade-off: raising alpha deepens the
    certificate margin (Eq. 13) while also raising the Eq. (12) ceiling on how
    fast the certified stiffness is *allowed* to grow, ``dot P <= 2*alpha*P``.
    The realized ``||K_dot||`` is left out of this figure on purpose: on this
    demo the gamma-driven intent-tracking flow already dominates the drive, so
    the certificate floor never binds and the executed rate does not move
    with alpha -- only the certified ceiling and the margin do.
    """
    worst_residual = []
    ceiling_rate = []
    for alpha in ALPHA_SWEEP:
        trace = certificate_trace(demo, alpha, PAPER_GAMMA)
        worst_residual.append(float(trace.certificate_residual.max()))
        p_max = float((trace.max_eig_K - trace.k_min).max())
        ceiling_rate.append(2.0 * alpha * p_max)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    axes[0].plot(ALPHA_SWEEP, worst_residual, "o-", color="tab:purple")
    axes[0].axhline(0.0, color="black", linewidth=1.0)
    axes[0].set_xlabel(r"$\alpha$", fontsize=12)
    axes[0].set_ylabel("worst-case certificate residual", fontsize=11)
    axes[0].set_title(r"Certificate margin deepens with $\alpha$ (Eq. 13)", fontsize=13)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(ALPHA_SWEEP, ceiling_rate, "s-", color="tab:blue")
    axes[1].set_xlabel(r"$\alpha$", fontsize=12)
    axes[1].set_ylabel(r"$2\alpha\max_t\lambda_{\max}(P(t))$ [N/(m$\cdot$s)]", fontsize=11)
    axes[1].set_title(r"...raising the Eq. (12) certified growth-rate ceiling", fontsize=13)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    figure.suptitle(
        "{}: {} — $\\alpha$-sweep trade-off (Sec. III-C)".format(task_title, demo.demo_id),
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


# --------------------------------------------------------------------------
# verification table
# --------------------------------------------------------------------------


def write_certificate_table(
    traces: list[DemoCertificateTrace], session_dir: Path, task: str, out_path: Path
) -> None:
    title, _, _ = task_labels(task)
    k_min = traces[0].k_min
    all_min_eig = np.concatenate([tr.min_eig_K for tr in traces])
    all_residual = np.concatenate([tr.certificate_residual for tr in traces])
    all_damping_margin = np.concatenate([tr.damping_margin_eig for tr in traces])

    floor_ok = bool(all_min_eig.min() >= k_min - 1e-6)
    certificate_ok = bool(all_residual.max() < 1e-6)
    damping_ok = bool(all_damping_margin.min() > -1e-6)

    lines = [
        "# {}: Section III certificate verification".format(title),
        "",
        "**Session**: `{}`  ".format(session_dir),
        "**Demonstrations**: {}  ".format(len(traces)),
        "**alpha={:g}, gamma={:g}, damping margin={:g}, k_min={:g}**".format(
            PAPER_ALPHA, PAPER_GAMMA, PAPER_DAMPING_MARGIN, k_min
        ),
        "",
        "Every row is read directly from `experiments/safeilosa_core.py:PaperSafeILoSALayer`'s "
        "per-step diagnostics while replaying the recorded demonstration plus its interactive "
        "corrections (the same construction `session_plots.py` uses to build "
        "`table3_ilosa_vs_safeilosa.md`); nothing about that layer is changed here, only which of "
        "its diagnostics get surfaced.",
        "",
        "| Certificate | Requirement | Observed (session-wide) | Status |",
        "| :--- | :--- | ---: | :---: |",
        "| Stiffness floor (Eq. 8/12) | $\\lambda_{{\\min}}(K(t))\\ge k_{{\\min}}$ | min = {:.4f} N/m | {} |".format(
            all_min_eig.min(), "PASS" if floor_ok else "FAIL"
        ),
        "| Stability certificate (Eq. 13) | $\\dot K+\\alpha\\dot D-2\\alpha K\\preceq 0$ | max eig = {:.4f} | {} |".format(
            all_residual.max(), "PASS" if certificate_ok else "FAIL"
        ),
        "| Damping slack (Eq. 6) | $D-\\alpha H\\succ 0$ | min eig = {:.4f} | {} |".format(
            all_damping_margin.min(), "PASS" if damping_ok else "FAIL"
        ),
        "",
        "## Per-demo detail",
        "",
        "| Demo | Corrections | min λ(K) | max certificate residual | min damping margin | mean ‖e_K‖_F | Plot |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for trace in traces:
        plot_name = "{}_certificate.png".format(trace.demo_id)
        lines.append(
            "| `{}` | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | [{}](per_demo/{}) |".format(
                trace.demo_id,
                trace.corrections,
                trace.min_eig_K.min(),
                trace.certificate_residual.max(),
                trace.damping_margin_eig.min(),
                trace.bias_fro.mean(),
                plot_name,
                plot_name,
            )
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def process_session(session_dir: Path, alpha_sweep: bool) -> None:
    session = json.loads((session_dir / "session.json").read_text())
    task = session.get("task", session_dir.name)
    title, task_phrase, _ = task_labels(task)

    demo_dirs = sorted(
        path for path in session_dir.iterdir() if path.is_dir() and path.name.startswith("demo_")
    )
    if not demo_dirs:
        print("{}: no demonstrations, skipping".format(session_dir.name))
        return
    demos = [Demo(path) for path in demo_dirs]
    print("{}: {} demonstrations".format(session_dir.name, len(demos)))

    out_dir = session_dir / "plots" / "section3_certificate"
    per_demo_dir = out_dir / "per_demo"
    per_demo_dir.mkdir(parents=True, exist_ok=True)

    traces: list[DemoCertificateTrace] = []
    for demo in demos:
        trace = certificate_trace(demo, PAPER_ALPHA, PAPER_GAMMA)
        traces.append(trace)
        plot_demo_certificate(trace, task_phrase, per_demo_dir / "{}_certificate.png".format(trace.demo_id))
    print("  {} per-demo certificate plots written".format(len(traces)))

    plot_session_certificate_summary(traces, title, out_dir / "session_certificate_summary.png")
    write_certificate_table(traces, session_dir, task, out_dir / "certificate_verification.md")
    print("  session summary + verification table written")

    if alpha_sweep:
        representative = max(demos, key=lambda demo: demo.corrections)
        sweep_dir = session_dir / "plots" / "section3_alpha_sweep"
        sweep_dir.mkdir(parents=True, exist_ok=True)
        plot_alpha_sweep(representative, title, sweep_dir / "alpha_sweep_tradeoff.png")
        print("  alpha-sweep trade-off written (representative demo {})".format(representative.demo_id))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path, help="session directories")
    parser.add_argument(
        "--no-alpha-sweep",
        action="store_true",
        help="skip the Sec. III-C alpha-sweep trade-off plot",
    )
    args = parser.parse_args()
    for session_dir in args.sessions:
        process_session(session_dir.resolve(), alpha_sweep=not args.no_alpha_sweep)


if __name__ == "__main__":
    main()
