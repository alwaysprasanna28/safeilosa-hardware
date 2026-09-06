"""Durable, non-ROS primitives for hardware demonstration experiments.

The robot-side recorder only calls :func:`ExperimentStore.commit_demo`.  GP
training and correction rebuilds are intentionally separate processes so a
slow server cannot interfere with data capture or robot control.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import sklearn
from sklearn.gaussian_process.kernels import ConstantKernel as C
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from ILoSA.gaussian_process import InteractiveGP


# v2 adds the optional torque-telemetry groups.  v1 archives stay readable:
# the torque fields are validated only when present, so the existing
# kinematics-only sessions still load and replay unchanged.
SCHEMA_VERSION = 2
RAW_REQUIRED = (
    "time_monotonic_s",
    "time_ros_s",
    "position_m",
    "orientation_wxyz",
    "joint_position_rad",
    "gripper_width_m",
)

# Full-rate stream from /certified_torque_state, on its own time base.  The
# saturation and certificate metrics are computed from these, because
# torque-rate saturation is a 1 ms event that a 10 Hz recording loop cannot
# see.  Values are the per-sample widths.
TORQUE_STREAM_FIELDS = {
    "torque_time_monotonic_s": (),
    "torque_time_ros_s": (),
    "torque_q": (7,),
    "torque_dq": (7,),
    "torque_tau_J": (7,),
    "torque_tau_J_d": (7,),
    "torque_tau_ext_hat_filtered": (7,),
    "torque_tau_d_unsaturated": (7,),
    "torque_tau_d_commanded": (7,),
    "torque_tau_task": (7,),
    "torque_tau_bias": (7,),
    "torque_jacobian": (6, 7),
    "torque_cartesian_error": (6,),
    "torque_cartesian_velocity": (6,),
    "torque_wrench_ext": (6,),
    "torque_cartesian_stiffness": (6,),
    "torque_cartesian_damping": (6,),
    "torque_mass": (7, 7),
    "torque_coriolis": (7,),
    "torque_gravity": (7,),
    "torque_rate_saturated": (),
    "torque_limit_saturated": (),
    "torque_max_torque_utilisation": (),
    "torque_execution_layer": (),
}
# Constant across a session; stored once rather than per sample.
TORQUE_CONSTANT_FIELDS = ("torque_tau_limit_nm", "torque_tau_rate_limit_nm")
# One torque sample per kinematic sample, for cross-checking and for plots
# that need the two streams on a common index.
SAMPLED_TORQUE_FIELDS = {
    "sampled_" + name: shape
    for name, shape in TORQUE_STREAM_FIELDS.items()
}
JOB_TRANSITIONS = {
    "RAW": {"UPLOADING", "TRAINING", "FAILED"},
    "UPLOADING": {"REMOTE_QUEUED", "FAILED"},
    "REMOTE_QUEUED": {"REMOTE_TRAINING", "FAILED"},
    "REMOTE_TRAINING": {"REMOTE_COMPLETE", "FAILED"},
    "TRAINING": {"READY", "FAILED"},
    "REMOTE_COMPLETE": {"READY", "FAILED"},
    "READY": {"INTERACTING", "FAILED"},
    "INTERACTING": {"CORRECTION_PENDING", "COMPLETE", "FAILED"},
    "CORRECTION_PENDING": {"COMPLETE", "FAILED"},
    "COMPLETE": set(),
    "FAILED": set(),
}


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def resample(recorded_traj: np.ndarray, step: int = 2) -> np.ndarray:
    """Exact ILoSA ``data_prep.resample`` semantics without a ROS import."""
    if recorded_traj.ndim != 2 or recorded_traj.shape[1] != 3:
        raise ValueError("trajectory must have shape N x 3")
    if len(recorded_traj) <= step:
        raise ValueError("trajectory needs more samples than resample step")
    result = np.subtract(recorded_traj[step:, :], recorded_traj[:-step, :])
    for index in range(step):
        result = np.concatenate(
            (
                result,
                recorded_traj[-1, :].reshape(1, 3)
                - recorded_traj[-step + index, :].reshape(1, 3),
            ),
            axis=0,
        )
    return result


def validate_torque(
    arrays: dict[str, np.ndarray], require: bool = False
) -> dict[str, Any]:
    """Validate and summarize the torque groups of a raw archive.

    Returns a QC dictionary.  When no torque group is present this is
    ``{"present": False}`` unless ``require`` is set, which is what a data
    collection run should use: a session that silently records kinematics only
    is the failure this telemetry was added to prevent.
    """
    present = sorted(set(TORQUE_STREAM_FIELDS).intersection(arrays))
    if not present:
        if require:
            raise ValueError(
                "no torque telemetry in this demonstration. Check that the "
                "cartesian variable impedance controller is running with "
                "publish_certified_torque enabled and that "
                "/certified_torque_state is in `rostopic list`."
            )
        return {"present": False}
    missing = sorted(set(TORQUE_STREAM_FIELDS).difference(arrays))
    if missing:
        raise ValueError(
            "partial torque telemetry; missing: {}".format(", ".join(missing))
        )

    samples = len(arrays["torque_time_monotonic_s"])
    if samples < 2:
        raise ValueError("torque stream needs at least two samples")
    for name, shape in TORQUE_STREAM_FIELDS.items():
        expected = (samples,) + shape
        if arrays[name].shape != expected:
            raise ValueError(
                "torque field {} has shape {}, expected {}".format(
                    name, arrays[name].shape, expected
                )
            )
        if not np.all(np.isfinite(arrays[name])):
            raise ValueError("torque field {} contains non-finite values".format(name))

    stamps = arrays["torque_time_monotonic_s"]
    gaps = np.diff(stamps)
    if np.any(gaps <= 0.0):
        raise ValueError("torque timestamps are not strictly increasing")

    limits = arrays.get("torque_tau_limit_nm")
    if limits is None:
        raise ValueError("torque_tau_limit_nm is required alongside the stream")
    limits = np.asarray(limits, dtype=float).reshape(-1)
    if limits.shape != (7,) or np.any(limits <= 0.0):
        raise ValueError("torque_tau_limit_nm must be seven positive values")

    # tau_d_unsaturated == tau_task + tau_bias holds by construction in the
    # controller.  Checking it here catches a message-layout or byte-order
    # mistake at record time rather than after fifty demonstrations.
    residual = float(
        np.max(
            np.abs(
                arrays["torque_tau_d_unsaturated"]
                - arrays["torque_tau_task"]
                - arrays["torque_tau_bias"]
            )
        )
    )
    if residual > 1e-6:
        raise ValueError(
            "tau_task + tau_bias does not reproduce tau_d_unsaturated "
            "(max residual {:.3e} Nm)".format(residual)
        )

    commanded = np.abs(arrays["torque_tau_d_commanded"])
    utilisation = commanded / limits
    return {
        "present": True,
        "samples": int(samples),
        "duration_s": float(stamps[-1] - stamps[0]),
        "measured_rate_hz": float(1.0 / np.mean(gaps)),
        "maximum_gap_s": float(np.max(gaps)),
        "torque_decomposition_residual_nm": residual,
        "rate_saturated_fraction": float(
            np.mean(arrays["torque_rate_saturated"] > 0.5)
        ),
        "limit_saturated_fraction": float(
            np.mean(arrays["torque_limit_saturated"] > 0.5)
        ),
        "maximum_torque_utilisation": float(np.max(utilisation)),
        "mean_torque_utilisation": float(np.mean(utilisation)),
        "maximum_commanded_torque_nm": np.max(commanded, axis=0).tolist(),
        "tau_limit_nm": limits.tolist(),
    }


def validate_raw(
    arrays: dict[str, np.ndarray], require_torque: bool = False
) -> dict[str, Any]:
    missing = sorted(set(RAW_REQUIRED).difference(arrays))
    if missing:
        raise ValueError("missing raw fields: {}".format(", ".join(missing)))
    samples = len(arrays["time_monotonic_s"])
    if samples < 8:
        raise ValueError("demonstration needs at least eight samples")
    for key in RAW_REQUIRED:
        if len(arrays[key]) != samples:
            raise ValueError("field {} has a different sample count".format(key))
        if not np.all(np.isfinite(arrays[key])):
            raise ValueError("field {} contains non-finite values".format(key))
    if arrays["position_m"].shape != (samples, 3):
        raise ValueError("position_m must have shape N x 3")
    if arrays["orientation_wxyz"].shape != (samples, 4):
        raise ValueError("orientation_wxyz must have shape N x 4")
    if arrays["joint_position_rad"].shape != (samples, 7):
        raise ValueError("joint_position_rad must have shape N x 7")
    if arrays["gripper_width_m"].shape not in ((samples,), (samples, 1)):
        raise ValueError("gripper_width_m must have shape N or N x 1")
    delta_time = np.diff(arrays["time_monotonic_s"])
    if np.any(delta_time <= 0.0):
        raise ValueError("monotonic timestamps are not strictly increasing")
    quaternion_error = np.max(
        np.abs(np.linalg.norm(arrays["orientation_wxyz"], axis=1) - 1.0)
    )
    if quaternion_error > 1e-3:
        raise ValueError("orientation quaternion is not normalized")
    path_length = float(
        np.sum(np.linalg.norm(np.diff(arrays["position_m"], axis=0), axis=1))
    )
    return {
        "accepted": True,
        "schema_version": SCHEMA_VERSION,
        "samples": samples,
        "duration_s": float(
            arrays["time_monotonic_s"][-1] - arrays["time_monotonic_s"][0]
        ),
        "measured_rate_hz": float(1.0 / np.mean(delta_time)),
        "maximum_gap_s": float(np.max(delta_time)),
        "path_length_m": path_length,
        "maximum_quaternion_norm_error": float(quaternion_error),
        "torque": validate_torque(arrays, require=require_torque),
    }


@dataclass(frozen=True)
class ModelConfig:
    seed: int = 7
    optimizer_restarts: int = 20
    attractor_limit_m: float = 0.04
    stiffness_min_n_per_m: float = 0.0
    stiffness_max_n_per_m: float = 2000.0
    resample_step: int = 2


@dataclass(frozen=True)
class JobRequest:
    demo_id: str
    raw_demo_sha256: str
    model_config: ModelConfig
    created_at: str
    source_code_sha256: str = ""

    def to_json(self) -> dict[str, Any]:
        value = asdict(self)
        value["model_config"] = asdict(self.model_config)
        return value

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "JobRequest":
        return cls(
            demo_id=value["demo_id"],
            raw_demo_sha256=value["raw_demo_sha256"],
            model_config=ModelConfig(**value["model_config"]),
            created_at=value["created_at"],
            source_code_sha256=value.get("source_code_sha256", ""),
        )


class ExperimentStore:
    """Owns local artifacts and durable, one-file-per-job state."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.queue_dir = self.root / "queue"

    def initialize(self, session_metadata: dict[str, Any]) -> None:
        if (self.root / "session.json").exists():
            raise FileExistsError("session already exists: {}".format(self.root))
        self.queue_dir.mkdir(parents=True, exist_ok=False)
        metadata = dict(session_metadata)
        metadata.update(
            {
                "schema_version": SCHEMA_VERSION,
                "created_at": now_iso(),
                "host": platform.node(),
            }
        )
        atomic_json(self.root / "session.json", metadata)

    def demo_dir(self, demo_id: str) -> Path:
        if not demo_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in demo_id):
            raise ValueError("demo ID may only contain letters, digits, _ and -")
        return self.root / demo_id

    def job_path(self, demo_id: str) -> Path:
        return self.queue_dir / (demo_id + ".json")

    def read_job(self, demo_id: str) -> dict[str, Any]:
        return load_json(self.job_path(demo_id))

    def write_job(self, job: dict[str, Any]) -> None:
        job = dict(job)
        job["updated_at"] = now_iso()
        atomic_json(self.job_path(job["demo_id"]), job)

    def transition(self, demo_id: str, status: str, **updates: Any) -> dict[str, Any]:
        job = self.read_job(demo_id)
        before = job["status"]
        if status not in JOB_TRANSITIONS.get(before, set()):
            raise ValueError("invalid job transition {} -> {}".format(before, status))
        job["status"] = status
        job.update(updates)
        self.write_job(job)
        return job

    def jobs(self, statuses: Iterable[str] | None = None) -> list[dict[str, Any]]:
        wanted = set(statuses) if statuses is not None else None
        values = []
        for path in sorted(self.queue_dir.glob("*.json")):
            job = load_json(path)
            if wanted is None or job["status"] in wanted:
                values.append(job)
        return values

    def commit_demo(
        self,
        demo_id: str,
        arrays: dict[str, np.ndarray],
        metadata: dict[str, Any],
        model_config: ModelConfig,
        source_code_sha256: str = "",
        require_torque: bool = False,
    ) -> dict[str, Any]:
        demo_dir = self.demo_dir(demo_id)
        if demo_dir.exists() or self.job_path(demo_id).exists():
            raise FileExistsError("demo already exists: {}".format(demo_id))
        qc = validate_raw(arrays, require_torque=require_torque)
        raw_path = demo_dir / "raw_demo.npz"
        atomic_npz(raw_path, **arrays)
        raw_hash = sha256(raw_path)
        full_metadata = dict(metadata)
        full_metadata.update(
            {
                "schema_version": SCHEMA_VERSION,
                "demo_id": demo_id,
                "accepted_at": now_iso(),
                "raw_demo_sha256": raw_hash,
            }
        )
        request = JobRequest(
            demo_id=demo_id,
            raw_demo_sha256=raw_hash,
            model_config=model_config,
            created_at=now_iso(),
            source_code_sha256=source_code_sha256,
        )
        atomic_json(demo_dir / "metadata.json", full_metadata)
        atomic_json(demo_dir / "qc_raw.json", qc)
        atomic_json(demo_dir / "job_request.json", request.to_json())
        job = {
            "demo_id": demo_id,
            "status": "RAW",
            "raw_demo_sha256": raw_hash,
            "attempt": 0,
            "created_at": now_iso(),
        }
        self.write_job(job)
        return job


def train_baseline(job_dir: Path) -> dict[str, Any]:
    """Train and validate a model bundle for a committed job directory."""
    job_dir = Path(job_dir)
    request = JobRequest.from_json(load_json(job_dir / "job_request.json"))
    raw_path = job_dir / "raw_demo.npz"
    if sha256(raw_path) != request.raw_demo_sha256:
        raise ValueError("raw demo hash does not match job request")
    with np.load(raw_path, allow_pickle=False) as archive:
        raw = {name: archive[name] for name in archive.files}
    raw_qc = validate_raw(raw)
    cfg = request.model_config
    trajectory = raw["position_m"]
    delta = resample(trajectory, cfg.resample_step)
    d_k = np.zeros_like(trajectory)
    training_path = job_dir / "derived_training.npz"
    atomic_npz(
        training_path,
        training_traj=trajectory,
        training_delta=delta,
        training_dK=d_k,
        training_ori=raw["orientation_wxyz"],
        training_gripper=raw["gripper_width_m"],
    )
    np.random.seed(cfg.seed)
    kernel = (
        C(
            constant_value=0.01,
            constant_value_bounds=[0.0005, cfg.attractor_limit_m],
        )
        * RBF(
            length_scale=[0.1, 0.1, 0.1], length_scale_bounds=[0.025, 0.2]
        )
        + WhiteKernel(0.00025, [0.0001, 0.0005])
    )
    started = time.monotonic()
    delta_gp = InteractiveGP(
        X=trajectory,
        Y=delta,
        y_lim=[-cfg.attractor_limit_m, cfg.attractor_limit_m],
        kernel=kernel,
        n_restarts_optimizer=cfg.optimizer_restarts,
    )
    delta_gp.fit()
    stiffness_gp = InteractiveGP(
        X=trajectory,
        Y=d_k,
        y_lim=[cfg.stiffness_min_n_per_m, cfg.stiffness_max_n_per_m],
        kernel=delta_gp.kernel_,
        optimizer=None,
    )
    stiffness_gp.fit()
    for point in trajectory:
        mean, sigma, _ = delta_gp.predict(point.reshape(1, 3))
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(sigma)):
            raise ValueError("non-finite attractor GP prediction")
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "raw_demo_sha256": request.raw_demo_sha256,
        "source_code_sha256": request.source_code_sha256,
        "model_config": asdict(cfg),
        "Delta": delta_gp,
        "Stiffness": stiffness_gp,
        "training_orientation_wxyz": raw["orientation_wxyz"],
        "training_gripper_width_m": raw["gripper_width_m"],
        "scikit_learn_version": sklearn.__version__,
    }
    models_dir = job_dir / "models"
    bundle_path = models_dir / "baseline_bundle.pkl"
    atomic_pickle(bundle_path, bundle)
    with bundle_path.open("rb") as stream:
        reloaded = pickle.load(stream)
    if reloaded["raw_demo_sha256"] != request.raw_demo_sha256:
        raise ValueError("baseline bundle reload hash mismatch")
    qc = {
        "accepted": True,
        "raw_qc": raw_qc,
        "raw_demo_sha256": request.raw_demo_sha256,
        "baseline_bundle_sha256": sha256(bundle_path),
        "training_duration_s": time.monotonic() - started,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    atomic_json(job_dir / "qc_model.json", qc)
    atomic_json(
        job_dir / "result.json",
        {
            "status": "COMPLETE",
            "demo_id": request.demo_id,
            "raw_demo_sha256": request.raw_demo_sha256,
            "baseline_bundle_sha256": qc["baseline_bundle_sha256"],
        },
    )
    return qc


def correction_transaction(
    bundle: dict[str, Any],
    x_m: np.ndarray,
    delta_increment_m: np.ndarray,
    stiffness_increment_n_per_m: np.ndarray,
    theta: float = 0.4,
) -> dict[str, Any]:
    """Create a fully specified GP update transaction before applying it."""
    delta_gp = bundle["Delta"]
    stiffness_gp = bundle["Stiffness"]
    x = np.asarray(x_m, dtype=float).reshape(1, 3)
    delta_mean, sigma, _ = delta_gp.predict(x)
    stiffness_mean, _, _ = stiffness_gp.predict(x, return_std=False)
    uncertain = bool(np.asarray(delta_gp.is_uncertain(theta=theta)).item())
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": now_iso(),
        "x_m": x[0].tolist(),
        "delta_mean_before_m": np.asarray(delta_mean[0]).tolist(),
        "stiffness_mean_before_n_per_m": np.asarray(stiffness_mean[0]).tolist(),
        "sigma_before": float(np.asarray(sigma).item()),
        "theta": float(theta),
        "is_uncertain": uncertain,
        "delta_increment_m": np.asarray(delta_increment_m, dtype=float).reshape(3).tolist(),
        "stiffness_increment_n_per_m": np.asarray(
            stiffness_increment_n_per_m, dtype=float
        ).reshape(3).tolist(),
    }


def apply_transaction(bundle: dict[str, Any], transaction: dict[str, Any]) -> dict[str, Any]:
    """Apply a recorded transaction exactly, without reinterpreting feedback."""
    updated = copy.deepcopy(bundle)
    x = np.asarray(transaction["x_m"], dtype=float).reshape(1, 3)
    delta_gp = updated["Delta"]
    stiffness_gp = updated["Stiffness"]
    delta_mean, _, _ = delta_gp.predict(x)
    stiffness_mean, _, _ = stiffness_gp.predict(x, return_std=False)
    if not np.allclose(delta_mean[0], transaction["delta_mean_before_m"], atol=1e-10):
        raise ValueError("transaction does not match baseline attractor intent")
    if not np.allclose(
        stiffness_mean[0], transaction["stiffness_mean_before_n_per_m"], atol=1e-10
    ):
        raise ValueError("transaction does not match baseline stiffness intent")
    uncertain = bool(transaction["is_uncertain"])
    delta_gp.update_with_k(
        x=x,
        mu=delta_mean[0],
        epsilon_mu=np.asarray(transaction["delta_increment_m"]),
        is_uncertain=uncertain,
    )
    stiffness_gp.update_with_k(
        x=x,
        mu=stiffness_mean[0],
        epsilon_mu=np.asarray(transaction["stiffness_increment_n_per_m"]),
        is_uncertain=uncertain,
    )
    return updated


def assert_intent_equal(left: dict[str, Any], right: dict[str, Any]) -> None:
    for name in ("Delta", "Stiffness"):
        for field in ("X", "Y", "K_inv"):
            if not np.array_equal(getattr(left[name], field), getattr(right[name], field)):
                raise AssertionError("paired intent differs at {}.{}".format(name, field))


def rebuild_from_transactions(
    job_dir: Path, transactions: list[dict[str, Any]], label: str = "shared"
) -> Path:
    job_dir = Path(job_dir)
    baseline_path = job_dir / "models" / "baseline_bundle.pkl"
    with baseline_path.open("rb") as stream:
        updated = pickle.load(stream)
    for transaction in transactions:
        updated = apply_transaction(updated, transaction)
    out = job_dir / "interactive" / (label + "_updated_bundle.pkl")
    atomic_pickle(out, updated)
    return out
