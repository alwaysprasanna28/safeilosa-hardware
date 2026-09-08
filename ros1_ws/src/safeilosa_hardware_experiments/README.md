---
title: Safe-ILoSA Hardware Experiment Workspace
tags:
  - ros
  - ros1
  - catkin
  - safe-ilosa
  - hardware-experiments
---

# Safe-ILoSA hardware experiment workspace

This ROS1/catkin package exposes the Safe-ILoSA demonstration collection and interactive-correction tools through `rosrun`. It does not replace the Franka controller or make Python a real-time safety controller.

## What is included

- `collect_demos`: record one or more kinesthetic demos, perform immediate QC, save immutable local artifacts, and queue GP training.
- `dispatch_queue`: run the GP queue locally for commissioning or on the SSH server for hardware collection.
- `dispatch_corrections`: rebuild and hash-verify the post-interaction correction transactions on the same server.
- `run_live_ilosa_corrections`: run the live ILoSA teaching pass and save exact correction transactions after the controller stops.
- `run_interactive_queue`: deterministically rebuild and compare the paired ILoSA/Safe-ILoSA intent models.
- `check_torque_stream`: pre-flight check that `/certified_torque_state` is live, correctly decomposed, and fast enough. Run it before every session.
- `torque_metrics`: compute the torque-saturation and certificate-violation columns from a collected session.
- `run_paired_execution`: Experiment 1 — run both execution layers on the robot over the same recorded corrections.
- `analyze_paired_execution`: paired per-demo statistics for Experiment 1.

## Experiment 1 (paired closed-loop comparison)

The full protocol, safety notes and analysis rationale live in
[experiments/hardware/EXPERIMENT1.md](../../../experiments/hardware/EXPERIMENT1.md). In short: both execution
layers drive the real robot over the same recorded correction stream, so
learned intent is identical (verified by hashing the GP arrays) and only
execution differs.

This requires the rebuilt controller for two topics —
`/certified_torque_state` and `/cartesian_impedance_command`. The second is
mandatory, not convenient: the governor contracts the *damping* slack, and the
stock controller welds `D = 2*sqrt(K)`, so without it beta has nothing to act
on and the governor cannot run on hardware at all.

```bash
rosrun safeilosa_hardware_experiments check_torque_stream --minimum-rate-hz 900
rosrun safeilosa_hardware_experiments run_paired_execution plan \
  --session /abs/path/hardware_runs/<session> \
  --experiment-root /abs/path/experiment1/<task> --seed 20260910
rosrun safeilosa_hardware_experiments run_paired_execution run \
  --experiment-root /abs/path/experiment1/<task>
rosrun safeilosa_hardware_experiments analyze_paired_execution \
  --experiment-root /abs/path/experiment1/<task>
```

## Joint-torque telemetry

The first hardware sessions recorded kinematics only, so the torque-saturation
and certificate-violation results could not be reported. The Cartesian
variable-impedance controller now publishes `/certified_torque_state` at the
control rate, carrying the commanded torque before and after the rate limiter,
its `tau_task`/`tau_bias` split, the 6x7 Jacobian, the 7x7 mass matrix, the
coriolis and gravity torques, the pose error, the task velocity, the external
wrench, and the joint torque limits.

The mass matrix is what makes the shaped inertia recoverable offline: the
task-space inertia is `Lambda = (J M^-1 J^T)^-1`. Without it the replay must
assume `H = I` (which is what `session_plots.py` passes today), and
Assumption 1 -- constant shaped inertia, which the paper calls its one
irreducible assumption -- cannot be checked at all.

Those are exactly the quantities the certificate-aware torque governor needs:
without a Jacobian, a torque bias and joint limits, `_governor()` in
`experiments/safeilosa_core.py` returns `beta = 1.0` unconditionally and the
governor does nothing during offline replay.

Two properties of the capture matter:

- Torque-rate saturation is a per-tick event at 1 kHz. The kinesthetic
  recorder runs at 10 Hz and the interactive controller at 100 Hz, so torque is
  buffered on the subscriber thread at the full rate with its own time base
  rather than sampled on the recording loop. A second, decimated copy
  (`sampled_torque_*`) is stored one-per-kinematic-sample for cross-checking.
- The controller publishes through a realtime publisher with `trylock()`, so a
  slow or absent subscriber drops telemetry samples rather than delaying a
  joint command.

`collect_demos record` and `run_live_ilosa_corrections` now **fail up front**
if the stream is missing. Pass `--no-torque` to override, but a session
recorded that way cannot support the actuator-feasibility results.

The controller accepts two parameters: `publish_certified_torque` (default
`true`) and `torque_publish_divider` (default `1`, i.e. the full 1 kHz). Raise
the divider to 10 for a 100 Hz stream if bandwidth or disk is a concern —
at the cost of missing most rate-saturation events.

The real implementations live in `../../../experiments/hardware/`. The package provides ROS launch points without duplicating the experiment code.

## Prerequisites

- ROS1 and a catkin build environment.
- Franka ROS stack, the kinesthetic/gravity-compensation controller, Cartesian impedance controller, state topics, and SpaceMouse topics active.
- The ILoSA Python dependencies from `ILoSA/requirements.txt`.
- A separate server with the frozen dependencies in `experiments/hardware/requirements-worker.txt` for reportable GP training.
- Emergency stop, collision limits, workspace limits, and hardware safety checks verified independently of Python.

## Build

From the workspace root:

```bash
cd ~/safeilosa-hardware/ros1_ws
catkin_make
source devel/setup.bash
export SAFEILOSA_REPO_ROOT=~/safeilosa-hardware
```

If this workspace is built with `catkin build`, source `devel/setup.bash` from that build instead. Do not mix ROS1 and ROS2 environments in the same terminal.

The robot-side Python environment must use the same NumPy, SciPy, and scikit-learn versions as the server worker. GP pickle loading across scikit-learn versions is blocked by the live runner. The tested server environment is Python 3.10 with NumPy 1.24.3, SciPy 1.10.1, and scikit-learn 1.2.0.

## Commissioning sequence

Run every command only after the ROS1 workspace and robot controller are sourced and healthy.

```bash
roscore
rostopic list
rosrun safeilosa_hardware_experiments collect_demos --help
rosrun safeilosa_hardware_experiments dispatch_queue --help
```

Then confirm the torque stream before touching the robot. This takes ten
seconds and is the check that would have caught the kinematics-only sessions:

```bash
rosrun safeilosa_hardware_experiments check_torque_stream \
  --duration 5 --minimum-rate-hz 900
```

First validate the non-robot pipeline from the repository root:

```bash
python3 experiments/hardware/trial_pipeline_check.py \
  --workspace /tmp/safeilosa_hardware_pipeline_trial \
  --demos 3
```

Then perform one stationary topic/logger check, one free-space demo, one server model job, and one free-space correction before contact work.

## Hardware collection workflow

Terminal 1: run the worker queue. It must not be run inside the robot recording process.

```bash
rosrun safeilosa_hardware_experiments dispatch_queue \
  --session /absolute/path/to/hardware_runs/2026-07-22_box_pushing \
  --ssh-target YOUR_SSH_HOST_ALIAS \
  --remote-root /absolute/server/job/root \
  --remote-worker /absolute/server/repo/experiments/hardware/remote_worker.py \
  --remote-python /absolute/server/.venv/bin/python \
  --watch
```

Terminal 2: record 50 accepted demos. Rejected attempts are not silently deleted; repeat the same demo ID.

```bash
rosrun safeilosa_hardware_experiments collect_demos record \
  --session /absolute/path/to/hardware_runs/2026-07-22_box_pushing \
  --experiment-id box_pushing_primary \
  --operator-id operator_01 \
  --task box_pushing \
  --count 50 \
  --auto-return
```

Wait until all 50 jobs are `READY`, then perform the live ILoSA teaching pass for a selected demo:

```bash
rosrun safeilosa_hardware_experiments run_live_ilosa_corrections \
  --session /absolute/path/to/hardware_runs/2026-07-22_box_pushing \
  --demo-id demo_0001
```

The live controller updates the ILoSA GP in memory. It writes exact correction
transactions only after the controller stops, together with
`interactive/execution_torque.npz`: the full-rate torque capture over the whole
execution window. Correction transactions carry `control_step` and
`time_monotonic_s` so they can be located in that stream.

This teaching pass runs the plain ILoSA path and attaches no certified
execution layer, so neither the governor nor the wrench clamp acts here — the
torque capture is the actuator record for later analysis, not evidence of a
governed run. The wrench clamp is currently computed but not applied on any
path; see finding H1 of the hardware code audit in the main research
repository.

Once a session is collected, compute the two columns that Table III currently
omits:

```bash
rosrun safeilosa_hardware_experiments torque_metrics \
  --session /absolute/path/to/hardware_runs/2026-09-10_box_pushing \
  --gamma 1.5
``` Rebuild that same transaction log for both ILoSA and Safe-ILoSA; do not collect separate human corrections for the two controller conditions.

## Readiness check

The workspace is ready only when all of the following are true:

- `rospy` imports after sourcing the workspace.
- `/cartesian_pose`, `/joint_states`, `/spacenav/offset`, `/certified_torque_state`, and the controller topics appear in `rostopic list`.
- `rosrun safeilosa_hardware_experiments check_torque_stream` reports PASS.
- A raw demo is saved with monotonic and ROS timestamps, and its `qc_raw.json` has `torque.present: true`.
- A server job returns a hash-verified model bundle and creates `READY`.
- The live correction pass logs transactions without missed controller deadlines.
- The paired rebuild reports identical GP intent arrays for ILoSA and Safe-ILoSA.

See the data-collection plan in the main research repository for the full experiment protocol, metrics, and safety conditions.
