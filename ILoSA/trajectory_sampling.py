"""
Trajectory sampling utilities for ILoSA-style learned dynamical systems.

Provides rollouts from a learned GP vector field and a helper to time-align a
batch of trajectories so they all pass through an attractor at the same discrete
time index (useful for batching / comparisons).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x.reshape(1, -1)
    return x


def _infer_gp_mean_and_std_fn(gp: Any) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray | None]]:
    """
    Returns a callable f(X)->(mean, std_or_var).

    Supports:
    - ILoSA.gaussian_process.InteractiveGP: predict(X, return_std=True) -> (mu, sigma, idx)
    - example.plot_ilosa_vector_field.RBF_GP: predict(X) -> (mean, std)
    - sklearn GPR-like: predict(X, return_std=True) -> (mean, std)
    """

    def fn(X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        X = _as_2d(X)
        try:
            out = gp.predict(X, return_std=True)
        except TypeError:
            out = gp.predict(X)

        if isinstance(out, tuple):
            if len(out) == 3:
                mean, std_or_var, _ = out
                return np.asarray(mean, dtype=float), None if std_or_var is None else np.asarray(std_or_var, dtype=float)
            if len(out) == 2:
                mean, std_or_var = out
                return np.asarray(mean, dtype=float), None if std_or_var is None else np.asarray(std_or_var, dtype=float)
            if len(out) == 1:
                return np.asarray(out[0], dtype=float), None

        return np.asarray(out, dtype=float), None

    return fn


def resample_path_by_arclength(path: np.ndarray, n_points: int) -> np.ndarray:
    """
    Resample a polyline to exactly n_points via arc-length parameterization.
    """
    path = np.asarray(path, dtype=float)
    if path.ndim != 2:
        raise ValueError(f"path must be 2D (T,D); got shape {path.shape}")
    n_points = int(n_points)
    if n_points < 2:
        raise ValueError("n_points must be >= 2")

    if path.shape[0] == 1:
        return np.repeat(path, n_points, axis=0)

    diffs = np.diff(path, axis=0)
    seg = np.linalg.norm(diffs, axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    if not np.isfinite(total) or total <= 0.0:
        s = np.linspace(0.0, 1.0, path.shape[0])
        t_new = np.linspace(0.0, 1.0, n_points)
    else:
        t_new = np.linspace(0.0, total, n_points)

    out = np.empty((n_points, int(path.shape[1])), dtype=float)
    for d in range(int(path.shape[1])):
        out[:, d] = np.interp(t_new, s, path[:, d])
    return out


@dataclass(frozen=True)
class RolloutResult:
    trajectory: np.ndarray  # (T,D)
    hit_index: int | None  # index in trajectory where attractor was reached
    hit_distance: float  # best distance encountered to attractor (or inf if none)


def rollout_gp_dynamics(
    gp: Any,
    x0: np.ndarray,
    *,
    max_steps: int = 2000,
    dt: float = 1.0,
    delta_clip: float | np.ndarray | None = None,
    attractor: np.ndarray | None = None,
    reach_tol: float = 1e-3,
    stop_on_small_step: bool = True,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> RolloutResult:
    """
    Roll out x_{k+1} = x_k + dt * f(x_k) where f is the GP mean prediction.

    For ILoSA's learned Delta GP, f(x) is already a per-control-step delta, so dt=1
    matches how the original code updates the robot state.
    """
    if rng is None:
        rng = np.random.default_rng()

    mean_std = _infer_gp_mean_and_std_fn(gp)
    x = np.asarray(x0, dtype=float).reshape(-1)
    traj = [x.copy()]

    hit_index: int | None = None
    hit_distance = float("inf")
    attractor_v = None if attractor is None else np.asarray(attractor, dtype=float).reshape(-1)

    for _ in range(int(max_steps)):
        if attractor_v is not None:
            dist_now = float(np.linalg.norm(x - attractor_v))
            hit_distance = min(hit_distance, dist_now)
            if dist_now <= float(reach_tol):
                hit_index = len(traj) - 1
                break

        mu, _ = mean_std(x.reshape(1, -1))
        step = np.asarray(mu, dtype=float).reshape(-1)

        if noise_std and noise_std > 0.0:
            step = step + float(noise_std) * rng.standard_normal(step.shape)

        if delta_clip is not None:
            clip = np.asarray(delta_clip, dtype=float)
            step = np.clip(step, -clip, clip)

        if stop_on_small_step and float(np.linalg.norm(step)) < float(reach_tol):
            break

        x = x + float(dt) * step
        traj.append(x.copy())

    return RolloutResult(trajectory=np.asarray(traj, dtype=float), hit_index=hit_index, hit_distance=float(hit_distance))


@dataclass(frozen=True)
class TimeAlignedSample:
    trajectories: np.ndarray  # (N,T,D)
    hit_indices: np.ndarray  # (N,) indices in raw rollouts (or -1)
    hit_distances: np.ndarray  # (N,) best distances encountered


def sample_time_aligned_trajectories(
    gp: Any,
    x0s: np.ndarray | Iterable[np.ndarray],
    *,
    attractor: np.ndarray,
    n_steps: int,
    pass_step: int | None = None,
    max_rollout_steps: int = 2000,
    dt: float = 1.0,
    delta_clip: float | np.ndarray | None = None,
    reach_tol: float = 1e-3,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> TimeAlignedSample:
    """
    Roll out from each x0, then time-align each polyline so all pass through the
    attractor at time index pass_step (default: last step), using interpolation.
    """
    if rng is None:
        rng = np.random.default_rng()

    X0 = np.asarray(list(x0s) if not isinstance(x0s, np.ndarray) else x0s, dtype=float)
    if X0.ndim == 1:
        X0 = X0.reshape(1, -1)

    attractor = np.asarray(attractor, dtype=float).reshape(-1)
    T = int(n_steps)
    if T < 2:
        raise ValueError("n_steps must be >= 2")
    pass_k = (T - 1) if pass_step is None else int(pass_step)
    if pass_k < 1 or pass_k >= T:
        raise ValueError("pass_step must be in [1, n_steps-1]")

    out = np.empty((int(X0.shape[0]), T, int(X0.shape[1])), dtype=float)
    hit_indices = np.full((int(X0.shape[0]),), -1, dtype=int)
    hit_distances = np.full((int(X0.shape[0]),), np.nan, dtype=float)

    for i in range(int(X0.shape[0])):
        rr = rollout_gp_dynamics(
            gp,
            X0[i],
            max_steps=max_rollout_steps,
            dt=dt,
            delta_clip=delta_clip,
            attractor=attractor,
            reach_tol=reach_tol,
            stop_on_small_step=True,
            noise_std=noise_std,
            rng=rng,
        )
        raw = rr.trajectory
        hit_indices[i] = int(rr.hit_index) if rr.hit_index is not None else -1
        hit_distances[i] = float(rr.hit_distance)

        path_pre = raw if rr.hit_index is None else raw[: rr.hit_index + 1]
        aligned_pre = resample_path_by_arclength(path_pre, pass_k + 1)
        aligned_pre[-1] = attractor  # force exact attractor at pass_step

        out[i, : pass_k + 1] = aligned_pre
        out[i, pass_k + 1 :] = attractor  # stay at attractor after passing

    return TimeAlignedSample(trajectories=out, hit_indices=hit_indices, hit_distances=hit_distances)

