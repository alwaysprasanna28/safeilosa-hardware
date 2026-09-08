"""Regression tests for the code-audit repairs.

Each test pins one behaviour that the hardware code audit demonstrated was
wrong.  The reproduction ids (R1, R5-R8) refer to that audit's
``reproduce_mismatches.py``, kept in the main research repository.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ILoSA.safe_execution import CertifiedExecution, DEFAULT_MAX_TELEMETRY_AGE_S
from experiments.safeilosa_core import SafeILoSAConfig, _feasible_scale


class _Publisher:
    def __init__(self):
        self.sent = []

    def send(self, k, d, nullspace, layer):
        self.sent.append((np.asarray(k), np.asarray(d), nullspace, layer))


class _Telemetry:
    """Minimal stand-in exposing the fields the adapter reads."""

    def __init__(self, row, age_s, tau_limit=None):
        self._row = row
        self._age = age_s
        self.tau_limit = np.full(7, 50.0) if tau_limit is None else tau_limit

    def latest_row(self):
        return self._row

    @property
    def latest_age_s(self):
        return self._age


def _config():
    return SafeILoSAConfig(alpha=6.0, gamma=1.5, damping_margin=5.0)


def _layer(telemetry=None, **kwargs):
    return CertifiedExecution(
        _Publisher(), telemetry, _config(), [600.0, 600.0, 600.0],
        control_steps=100, **kwargs
    )


# -- R5: infeasibility is not a contraction ----------------------------------

def test_feasible_scale_separates_infeasible_from_zero():
    # offset already exceeds the limit and no direction can help: infeasible.
    scale, feasible = _feasible_scale(
        np.array([2.0]), np.array([0.0]), np.array([1.0])
    )
    assert scale == 0.0 and feasible is False
    # offset fits on its own, the direction would break it: zero is feasible.
    scale, feasible = _feasible_scale(
        np.array([1.0]), np.array([10.0]), np.array([1.0])
    )
    assert scale == 0.0 and feasible is True


def test_infeasible_governor_is_reported_in_diagnostics():
    layer = _layer()
    result = layer.layer.step(
        np.array([600.0, 600.0, 600.0]),
        phase=0.0,
        jacobian=np.eye(3, 7),
        task_error=np.array([1.0, 0.0, 0.0]),
        velocity=np.zeros(3),
        torque_bias=np.full(7, 500.0),      # far beyond any limit
        torque_limits=np.full(7, 1.0),
    )
    assert result["diagnostics"]["governor_feasible"] == 0.0
    assert result["beta"] == 0.0


# -- R1: corrections reach the execution layer -------------------------------

def test_adaptation_stays_inert_without_a_correction():
    layer = _layer()
    for index in range(60):
        layer.command([600.0 + 8 * index] * 3, 200.0, 10.0)
    assert np.linalg.norm(layer.layer.theta_K) == 0.0
    assert np.linalg.norm(layer.layer.theta_D) == 0.0
    assert layer.corrections_seen == 0


def test_notify_correction_activates_adaptation_on_the_next_command():
    layer = _layer()
    layer.notify_correction()
    assert layer._correction_pending is True
    layer.command([700.0] * 3, 200.0, 10.0)
    # consumed by exactly one command, matching the GP update convention
    assert layer._correction_pending is False
    assert layer.history[-1]["feedback_active"] == 1.0
    layer.command([700.0] * 3, 200.0, 10.0)
    assert layer.history[-1]["feedback_active"] == 0.0


def test_corrections_produce_nonzero_learned_factors():
    layer = _layer()
    for index in range(60):
        if index % 10 == 0:
            layer.notify_correction()
        layer.command([600.0 + 8 * index] * 3, 200.0, 10.0)
    assert np.linalg.norm(layer.layer.theta_K) > 0.0
    assert layer.corrections_seen == 6


def test_replay_hook_notifies_the_execution_layer():
    from experiments.hardware.paired_execution import make_step_hook

    class _Robot:
        def __init__(self, layer):
            self.execution_layer = layer

    calls = []

    class _Recorder:
        def notify_correction(self):
            calls.append(True)

    robot = _Robot(_Recorder())
    applied: list[int] = []
    transaction = {"marker": 1}
    hook = make_step_hook(robot, {3: [transaction]}, applied)
    import experiments.hardware.paired_execution as pe

    original = pe.apply_transaction_live
    pe.apply_transaction_live = lambda *args, **kwargs: None
    try:
        hook(0)
        assert calls == []
        hook(3)
        assert calls == [True]
        assert applied == [3]
    finally:
        pe.apply_transaction_live = original


# -- R6: stale is not fresh --------------------------------------------------

def test_stale_telemetry_is_rejected():
    row = np.zeros(200)
    layer = _layer(_Telemetry(row, age_s=10.0))
    assert layer._governor_inputs() is None
    assert layer.stale_reason.startswith("stale")
    layer.command([600.0] * 3, 200.0, 10.0)
    assert layer.steps_with_stale_telemetry == 1
    assert layer.history[-1]["governor_active"] is False


def test_fresh_telemetry_is_accepted():
    from ILoSA.torque_telemetry import _WIDTH

    row = np.zeros(_WIDTH)
    layer = _layer(_Telemetry(row, age_s=0.5 * DEFAULT_MAX_TELEMETRY_AGE_S))
    assert layer._governor_inputs() is not None
    assert layer.stale_reason == ""


def test_non_finite_telemetry_is_rejected():
    from ILoSA.torque_telemetry import _WIDTH

    row = np.zeros(_WIDTH)
    row[5] = np.nan
    layer = _layer(_Telemetry(row, age_s=0.0))
    assert layer._governor_inputs() is None
    assert layer.stale_reason == "non-finite sample"


def test_latest_row_carries_receive_time_not_read_time():
    from ILoSA.torque_telemetry import TorqueTelemetry, _WIDTH

    telemetry = TorqueTelemetry()
    received = time.monotonic() - 5.0
    telemetry._latest = object()
    telemetry._latest_time = (received, 1.0)

    class _Stamp:
        secs, nsecs = 1, 0

    class _Header:
        stamp = _Stamp()

    class _Message:
        header = _Header()
        rate_saturated = limit_saturated = 0
        max_torque_utilisation = 0.0
        execution_layer = 1

    from ILoSA.torque_telemetry import _VECTOR_FIELDS

    for name, size in _VECTOR_FIELDS:
        setattr(_Message, name, [0.0] * size)
    telemetry._latest = _Message()
    row = telemetry.latest_row()
    assert row[0] == pytest.approx(received)
    assert telemetry.latest_age_s == pytest.approx(5.0, abs=0.5)


# -- H7: unsupported inertia is refused, not silently truncated --------------

def test_non_diagonal_shaped_inertia_is_refused():
    inertia = np.eye(3)
    inertia[0, 1] = inertia[1, 0] = 0.3
    with pytest.raises(ValueError, match="diagonal"):
        _layer(shaped_inertia=inertia)


# -- H1: the clamp is recorded as requested, not applied ---------------------

def test_history_marks_the_clamp_as_not_applied():
    layer = _layer()
    layer.command([600.0] * 3, 200.0, 10.0)
    entry = layer.history[-1]
    # the historical key is preserved for downstream consumers ...
    assert "wrench_clamp_scale" in entry and "energy_scale" in entry
    # ... and the companions record that neither reaches the robot
    assert entry["wrench_clamp_applied"] == 0.0
    assert entry["energy_scale_applied"] == 0.0


# -- R7/R8: tied ranks --------------------------------------------------------

def _analysis_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "analyze_paired_execution",
        ROOT / "experiments/hardware/analyze_paired_execution.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_average_ranks_share_tied_ranks():
    module = _analysis_module()
    assert list(module.average_ranks(np.array([1.0, 1.0]))) == [1.5, 1.5]
    assert list(module.average_ranks(np.array([5.0, 1.0, 5.0]))) == [2.5, 1.0, 2.5]


def test_rank_biserial_is_zero_and_order_independent_under_ties():
    module = _analysis_module()
    assert module.rank_biserial(np.array([1.0, -1.0])) == 0.0
    assert module.rank_biserial(np.array([-1.0, 1.0])) == 0.0


def test_tied_signed_rank_uses_exact_average_rank_enumeration():
    module = _analysis_module()
    result = module.wilcoxon_signed_rank(np.array([1.0, -1.0, -1.0]))
    assert result["tied_absolute_differences"] is True
    assert result["p_value"] == pytest.approx(1.0)
    assert "average ranks" in result["method"]


def test_one_sided_ties_match_the_manuscript_conditional_formula():
    module = _analysis_module()
    # All nonzero differences share a sign: p = 2^(1-m), the value the paper
    # reports for its four tasks.
    for m in (3, 5, 8):
        result = module.wilcoxon_signed_rank(np.ones(m))
        assert result["p_value"] == pytest.approx(2.0 ** (1 - m))


def test_zero_differences_are_counted_not_hidden():
    module = _analysis_module()
    result = module.wilcoxon_signed_rank(np.array([0.0, 0.0, 1.0, 1.0]))
    assert result["zeros_dropped"] == 2
    assert result["n"] == 2


# -- verification pass: findings from reviewing the repairs themselves --------

def test_stale_reason_exists_before_any_command():
    layer = _layer()
    assert layer.stale_reason == ""


def test_staleness_check_fails_closed_when_age_is_unavailable():
    """A freshness budget that cannot be evaluated must refuse, not skip."""
    from ILoSA.torque_telemetry import _WIDTH

    class _NoAge:
        tau_limit = np.full(7, 50.0)

        def latest_row(self):
            return np.zeros(_WIDTH)

    layer = _layer(_NoAge())
    assert layer._governor_inputs() is None
    assert layer.stale_reason == "age unavailable"
    # ... unless the caller explicitly opts out of the budget
    opted_out = _layer(_NoAge(), max_telemetry_age_s=None)
    assert opted_out._governor_inputs() is not None


def test_missing_torque_limits_are_distinguished_from_a_missing_sample():
    from ILoSA.torque_telemetry import _WIDTH

    class _NoLimits:
        tau_limit = None
        latest_age_s = 0.001

        def latest_row(self):
            return np.zeros(_WIDTH)

    layer = _layer(_NoLimits())
    assert layer._governor_inputs() is None
    assert layer.stale_reason == "no torque limits"


def test_diagonal_inertia_tolerance_admits_noise_but_not_coupling():
    noisy = np.eye(3)
    noisy[0, 1] = noisy[1, 0] = 1e-16
    _layer(shaped_inertia=noisy)  # must not raise
    coupled = np.eye(3)
    coupled[0, 1] = coupled[1, 0] = 0.05
    with pytest.raises(ValueError, match="diagonal"):
        _layer(shaped_inertia=coupled)


@pytest.mark.parametrize(
    "offset,direction,limits",
    [
        ([-20.0], [10.0], [1.0]),        # feasible set lies entirely above 1
        ([5.0], [10.0], [1.0]),          # feasible set lies entirely below 0
        ([2.0], [0.0], [1.0]),           # no direction can help
        ([1.0], [10.0], [1.0]),          # zero is feasible, growth is not
        ([0.0], [0.5], [1.0]),           # fully feasible
    ],
)
def test_feasible_scale_matches_a_brute_force_search(offset, direction, limits):
    offset = np.array(offset)
    direction = np.array(direction)
    limits = np.array(limits)
    scale, feasible = _feasible_scale(offset, direction, limits)
    grid = np.linspace(0.0, 1.0, 4001)
    admissible = (
        np.abs(offset[None, :] + grid[:, None] * direction[None, :])
        <= limits[None, :] + 1e-9
    ).all(axis=1)
    assert feasible == bool(admissible.any())
    if feasible:
        assert np.all(np.abs(offset + scale * direction) <= limits + 1e-9)


def test_one_signed_differences_use_the_closed_form_for_large_m():
    """The paper's four tasks all have one-signed differences.

    Sign enumeration is impossible at m=48, and a normal approximation is not
    the manuscript's calibration, so the closed form must be used.
    """
    module = _analysis_module()
    for m, expected in ((10, 2.0 ** -9), (31, 2.0 ** -30), (48, 2.0 ** -47)):
        result = module.wilcoxon_signed_rank(np.ones(m))
        assert result["p_value"] == pytest.approx(expected, rel=1e-12)
        assert "closed" not in result["method"]  # named for what it is
        assert "sign-flip" in result["method"]
    # sign does not matter, only that there is one of them
    assert module.wilcoxon_signed_rank(-np.ones(31))["p_value"] == pytest.approx(
        2.0 ** -30
    )


def test_average_ranks_matches_scipy_where_available():
    module = _analysis_module()
    try:
        from scipy.stats import rankdata
    except ImportError:  # pragma: no cover
        pytest.skip("scipy unavailable")
    rng = np.random.default_rng(1)
    for _ in range(200):
        values = rng.integers(0, 4, int(rng.integers(1, 12))).astype(float)
        assert np.allclose(
            module.average_ranks(values), rankdata(values, method="average")
        )


def test_tie_corrected_fallback_agrees_with_scipy():
    """The no-scipy path must not disagree with the library path."""
    module = _analysis_module()
    import builtins

    differences = np.r_[np.ones(30), -np.ones(12)]
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("scipy"):
            raise ImportError("scipy blocked for this test")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = blocked
    try:
        fallback = module.wilcoxon_signed_rank(differences)
    finally:
        builtins.__import__ = real_import
    library = module.wilcoxon_signed_rank(differences)
    assert "tie-corrected" in fallback["method"]
    assert fallback["p_value"] == pytest.approx(library["p_value"], rel=1e-6)


@pytest.mark.parametrize(
    "offset,direction,limits,expected_scale",
    [
        # Both cases were flagged by a randomised sweep as "feasible flag
        # disagrees with brute force".  They are grid artefacts: the admissible
        # interval is a sliver narrower than the search step, and the analytic
        # solver lands exactly on the binding constraint.  Pinned so the
        # boundary-tight behaviour is not "fixed" into a false negative later.
        (  # randomised sweep case 58612
            [-0.5483036033251114, 0.9644821773943767, -2.548799578961965, -2.354578338804457, -2.043925641486309],
            [6.488668713990739, -5.578810845146664, 15.508099591502685, -0.9103980535163538, 7.88571835681457],
            [0.4071544844786858, 0.14406113669492004, 2.135297856971207, 3.561469539229029, 1.3399947430428012],
            0.14725024961494143,
        ),
        (  # randomised sweep case 170046
            [-1.5111198136808186, 3.9770004025580317],
            [-3.968298147459468, -3.616031288053189],
            [1.9983796595031271, 3.534019751609055],
            0.12278811412752735,
        ),
    ],
)
def test_feasible_scale_is_exact_on_a_binding_constraint(
    offset, direction, limits, expected_scale
):
    offset = np.array(offset)
    direction = np.array(direction)
    limits = np.array(limits)
    scale, feasible = _feasible_scale(offset, direction, limits)
    assert feasible is True
    assert scale == pytest.approx(expected_scale, rel=1e-12)
    # The returned scale is itself the witness: it must satisfy every limit.
    # The analytic root can sit one float epsilon outside, so allow that much.
    residual = np.abs(offset + scale * direction) - limits
    assert residual.max() <= 1e-12
    # ... and at least one constraint is exactly binding, which is why a
    # coarse grid search misses this case entirely.
    assert residual.max() >= -1e-12


def test_a_feasible_flag_is_always_backed_by_its_own_witness():
    """Property check needing no grid: flag=True implies the scale works."""
    rng = np.random.default_rng(0)
    for _ in range(20000):
        n = int(rng.integers(1, 8))
        offset = rng.normal(0, 5, n)
        direction = rng.normal(0, 5, n)
        limits = np.abs(rng.normal(0, 3, n)) + 1e-3
        if rng.random() < 0.2:
            direction[rng.integers(0, n)] = 0.0
        scale, feasible = _feasible_scale(offset, direction, limits)
        if feasible:
            assert np.all(np.abs(offset + scale * direction) - limits <= 1e-9)
