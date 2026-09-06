"""
Top-level package exports.

This repository is used both with and without ROS. Keep imports here lightweight
and guard optional dependencies so offline utilities (e.g. plotting, GP rollouts)
work in plain Python environments.
"""

from __future__ import annotations

__all__: list[str] = []

# Always available: pure-Python rollout / sampling utilities.
from ILoSA.trajectory_sampling import rollout_gp_dynamics, sample_time_aligned_trajectories

__all__ += ["rollout_gp_dynamics", "sample_time_aligned_trajectories"]

# Optional: sklearn-based GP wrapper.
try:
    from ILoSA.gaussian_process import InteractiveGP

    __all__.append("InteractiveGP")
except Exception:
    InteractiveGP = None  # type: ignore[assignment]

# Optional: ROS-dependent robot interface and controller.
try:
    from ILoSA.panda import Panda

    __all__.append("Panda")
except Exception:
    Panda = None  # type: ignore[assignment]

try:
    from ILoSA.ILoSA import ILoSA

    __all__.append("ILoSA")
except Exception:
    ILoSA = None  # type: ignore[assignment]

