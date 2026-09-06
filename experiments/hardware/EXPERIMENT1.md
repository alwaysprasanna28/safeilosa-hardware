---
title: "Experiment 1 — Paired Closed-Loop Comparison of Execution Layers"
tags: [safe-ilosa, hardware, experiment, protocol]
---

# Experiment 1 — Paired closed-loop comparison of execution layers

## What this measures and why

The paper's contribution is stated as: Safe-ILoSA *"changes neither the
learning interface nor the task representation—only how learned impedance
intent is executed."*

This experiment is the direct operationalization of that sentence. Both
execution layers drive the real robot over the **same** recorded correction
stream, so the learned intent is identical and the only difference is
execution. Any difference in measured torque or task outcome is therefore
attributable to certified execution.

It replaces an open-loop replay analysis with a closed-loop measurement. That
matters because Theorem 1 is a statement about the coupled system: a replay
substitutes counterfactual gains into a trajectory that a *different*
controller produced, and cannot demonstrate closed-loop behaviour at all.

## Why the pairing is exact, and checkable

`InteractiveGP.update_with_k` is applied at the transaction's **recorded**
`x_m`, not at wherever the arm happens to be. The sequence of GP states is
therefore a pure function of (baseline bundle, transaction list) and is
completely independent of what the robot physically did.

Two consequences:

1. Replaying one transaction list to two arms yields **byte-identical** intent.
2. That can be *verified*, not asserted. Each trial records a SHA-256
   fingerprint of the GP arrays (`X`, `Y`, `K_inv`) for both `Delta` and
   `Stiffness`. The analysis drops any pair whose fingerprints disagree.

This is what turns the paper's weakest sentence — "identical by construction,
confirming that certified execution does not change learning-facing
behaviour" — from circular into a checked fact. Something identical *by
construction* cannot confirm anything; a fingerprint match can.

Each transaction also stores the GP prediction *before* it was applied. Those
are re-checked at injection time, so a divergence aborts the trial instead of
surfacing in the analysis.

## Prerequisites

The controller must be rebuilt. Experiment 1 depends on two additions that do
not exist in the stock `franka_human_friendly_controllers`:

- **`/certified_torque_state`** — full-rate telemetry (commanded torque before
  and after the rate limiter, the `tau_task`/`tau_bias` split, Jacobian, mass
  matrix, pose error, task velocity, joint limits).
- **`/cartesian_impedance_command`** — stiffness **and damping** in one
  message.

The second is not a convenience. The governor contracts the *damping* slack,
`D_beta = alpha*H + beta*S_D S_D^T`. The stock controller derives
`D = 2*sqrt(K)` internally, so with damping welded to stiffness **beta has
nothing to act on and the governor cannot be realised on hardware at all**.
`Panda.set_stiffness()` also issues seven blocking `update_configuration()`
service calls per control step, which cannot sustain 100 Hz.

Both arms publish on the same topic, so a measured difference cannot be an
artefact of one arm using dynamic_reconfigure and the other a topic. Once a
command arrives, dynamic_reconfigure stops writing gain targets, so a stray
rqt slider cannot overwrite certified gains mid-trial.

```bash
cd ~/safeilosa-hardware/ros1_ws
catkin_make            # or: colcon build --packages-select franka_human_friendly_controllers
source devel/setup.bash
export SAFEILOSA_REPO_ROOT=~/safeilosa-hardware
```

## Safety — read before running

**The arm moves under learned gains, and the uncertified arm has no governor.**

1. **Collision thresholds.** `franka_control/config/franka_control_node.yaml`
   ships every torque threshold at `100.0` Nm. The Panda's actual joint limits
   are 87/87/87/87/**12/12/12** Nm, so the thresholds exceed the real limits on
   all seven joints — by 8× on the wrist — and collision reflexes will
   effectively never fire. That is tolerable for gentle kinesthetic work. It is
   **not** tolerable for an experiment that deliberately drives toward torque
   limits. Lower them, at minimum for joints 5–7, before running.
2. The runner asks for confirmation before every trial. Use `--no-confirm`
   only in a caged cell.
3. **Escape** aborts the control loop. The hardware e-stop is the real stop.
4. Run free-space trials first. Only add contact once the certified arm has
   been observed to behave sanely.
5. If `/cartesian_impedance_command` stalls mid-trial the controller **holds**
   the last commanded impedance and logs an error — dropping stiffness abruptly
   while in contact is its own hazard. A trial that logs this is void.

## Running it

### 0. Pre-flight

```bash
rosrun safeilosa_hardware_experiments check_torque_stream \
  --duration 5 --minimum-rate-hz 900
```

Must report `PASS`. It verifies the message is importable (workspace rebuilt),
the rate, that `tau_task + tau_bias == tau_d_unsaturated`, and Jacobian rank.

### 1. Plan — freeze the trial order before collecting

```bash
rosrun safeilosa_hardware_experiments run_paired_execution plan \
  --session   /abs/path/hardware_runs/2026-09-10_box_pushing \
  --experiment-root /abs/path/experiment1/box_pushing \
  --seed 20260910 \
  --gamma 1.5 --alpha 6.0
```

Arm order is randomised **within** each demonstration from the seed. Keeping
the pair adjacent in time means slow drift — fixture wear, thermal state —
affects both arms nearly equally and cancels in the paired difference.
Trials are labelled "System A"/"System B" so outcome scoring is blind.

Record the seed and `manifest.json` in your pre-registration **before** the
first trial.

### 2. Run

```bash
rosrun safeilosa_hardware_experiments run_paired_execution run \
  --experiment-root /abs/path/experiment1/box_pushing
```

Per trial: confirm the fixture → the arm returns to start → executes with
corrections injected deterministically → torque and execution logs are written
→ you score the outcome blind. Interrupt any time; unrun trials stay `PENDING`.

Resume with the same command; run one trial with `--trial-index N`.

A trial that does not complete every step and every correction is marked
`VOID`, reported, and excluded. **Repeat void trials — do not analyse them.**

### 3. Analyse

```bash
rosrun safeilosa_hardware_experiments analyze_paired_execution \
  --experiment-root /abs/path/experiment1/box_pushing
```

## The statistics, and why they differ from Table III

Table III currently reports mean ± std per arm — for example
`1305.9±1043.7` vs `649.2±449.2` — and then explains the spread in a footnote:
*"most demos have small or no corrections while a minority with large
corrections dominate the peak."*

That between-demo variance is precisely what a paired design cancels. Each
demonstration contributes **one difference**, between two arms that ran on the
same fixture minutes apart with verified-identical intent.

So the analysis reports, per metric:

- median difference with a bootstrap 95% CI,
- how many demos improved vs worsened,
- matched-pairs rank-biserial effect size,
- two-sided **Wilcoxon signed-rank** p-value — no normality assumption, and
  robust to the minority of high-correction demos that dominate the mean.

Use the paired numbers in the paper. They are both more powerful and more
honest than the unpaired summary, and they retire the "the std is large"
objection rather than apologising for it.

Falls back to a normal approximation or an exact permutation test if scipy is
unavailable, so the analysis never silently reports nothing.

## Outcomes

Pre-register which is primary (default `peak_torque_utilisation`) and treat the
rest as secondary.

| Metric | Source |
|---|---|
| `peak_torque_utilisation` | max over t, joints of `\|tau\|/tau_limit` |
| `torque_saturation_rate` | fraction of steps at or over a joint limit |
| `rate_saturation_rate` | fraction where the 1 Nm/tick rate limiter engaged |
| `max_stiffness_rate` | `max ‖K̇‖`, the existing Table III column |
| `certificate_violation_rate` | steps where the KB residual is positive |
| `peak_contact_force_n` | from the filtered external wrench |
| `goal_error_m` | operator-scored, blind |

## Artifacts

```
experiment1/<task>/
  manifest.json                     trial order, seed, frozen analysis plan
  trials/trial_XXXX/
    trial.json                      intent fingerprint, completeness, torque QC
    execution.npz                   full-rate torque + per-step execution record
  analysis/
    paired_results.json
    paired_results.md
```

`execution.npz` carries `execution_beta`, `execution_wrench_clamp_scale` and
`execution_certificate_residual` for the certified arm — the governor's
behaviour, measured rather than replayed.

## Limitations to state in the paper

1. **Corrections were elicited under ILoSA.** Holding them fixed is what
   isolates the execution layer, but this experiment does not test whether a
   user would *teach* the certified system differently. That requires a
   separate end-to-end study with fresh human corrections per method; without
   it, the usability claim stays assumed rather than shown.
2. **Single robot, single lab, one operator's correction stream.**
3. **Assumption 1** (constant shaped inertia) — now quantifiable, since the
   mass matrix is logged: `Lambda = (J M^-1 J^T)^-1` can be tracked along every
   trajectory, turning a declared assumption into a measured one.
4. The certified layer runs with `H = I` unless a shaped inertia is supplied;
   the logged mass matrix lets you revisit that choice.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `CertifiedTorqueState is not importable` | Workspace not rebuilt or not re-sourced |
| `check_torque_stream` fails on rate | `torque_publish_divider` > 1; set it to 1 |
| `replay diverged: attractor intent at ...` | Wrong baseline bundle, or transactions from another session. The trial is void — do not override |
| `INTENT MISMATCH in N pairs` | The two arms did not receive identical corrections; repeat those pairs |
| `no /cartesian_impedance_command for ... s` | The Python node stalled; the trial is compromised |
| `stiffness[i]=... outside [0, 4000]` | A command was rejected outright rather than clamped, so the log always matches what was applied |

## Controller changes made for this experiment

Beyond the two new topics:

- **Fixed a latent bug.** `cartesian_stiffness_target_` and
  `cartesian_damping_target_` were never zero-initialised. Eigen fixed-size
  matrices are not zeroed by default, and only their diagonals are ever
  assigned, so the off-diagonals were whatever happened to be in memory — and
  the filter in `update()` carried them straight into the damping used by
  `tau_task`, giving undefined cross-axis coupling. Usually benign because
  fresh pages are zero, but undefined behaviour either way, and it matters far
  more now that damping is the quantity the governor contracts.
- **Known limitation:** impedance targets are written from the subscriber
  thread and read by the 1 kHz control loop without a lock. This mirrors what
  the existing dynamic_reconfigure callback already does, so it is not a new
  hazard, but commands now arrive at 100 Hz rather than occasionally. The
  controller filters toward the target with a ~50 ms time constant, which
  smooths any torn read. Worth revisiting with a double buffer if you see
  anything anomalous.
