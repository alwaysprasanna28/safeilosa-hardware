# Safe-ILoSA — hardware experiment workspace

Robot-side code for Safe-ILoSA hardware experiments: joint-torque telemetry,
certified execution, and **Experiment 1**, the paired closed-loop comparison of
the ILoSA and Safe-ILoSA execution layers.

This is a deployment repository. It carries only what the robot PC needs — the
analysis-heavy research tree (figures, videos, paper sources, recorded
sessions) lives elsewhere.

## Layout

```
ILoSA/                                    Python control package
  panda.py                                ROS interface + kinesthetic recording
  ILoSA.py                                learning/control loop, Replay_Control
  torque_telemetry.py                     /certified_torque_state capture
  safe_execution.py                       live certified + uncertified layers
experiments/
  safeilosa_core.py                       PaperSafeILoSALayer (certificate, governor)
  hardware/                               collection, replay, metrics, tests
    EXPERIMENT1.md                        >> the protocol: read this first <<
ros1_ws/src/
  franka_human_friendly_controllers/      patched Cartesian impedance controller
  safeilosa_hardware_experiments/         catkin package exposing the tools
```

## Why the controller had to change

Two additions to `cartesian_variable_impedance_controller`:

- **`/certified_torque_state`** — full-rate telemetry: commanded torque before
  and after the rate limiter, the `tau_task`/`tau_bias` split, the 6x7
  Jacobian, the 7x7 mass matrix, pose error, task velocity, joint limits.
  Published through a realtime publisher with `trylock()`, so a slow subscriber
  drops a sample rather than delaying a joint command.
- **`/cartesian_impedance_command`** — stiffness **and damping** together.

The second is required, not convenient. The certificate-aware governor
contracts the *damping* slack, `D_beta = alpha*H + beta*S_D S_D^T`. The stock
controller derives `D = 2*sqrt(K)` internally, so with damping welded to
stiffness **beta has nothing to act on and the governor cannot run on hardware
at all**. `Panda.set_stiffness()` also issued seven blocking
`update_configuration()` service calls per control step, which cannot sustain
100 Hz.

A latent bug was fixed alongside: `cartesian_stiffness_target_` and
`cartesian_damping_target_` were never zero-initialised. Eigen fixed-size
matrices are not zeroed by default and only their diagonals were ever assigned,
so the off-diagonals were uninitialised memory and the filter in `update()`
carried them into the damping used by `tau_task`.

## Build on the robot PC

Requires ROS 1, libfranka and the franka_ros stack (`franka_hw`, `franka_msgs`,
`franka_description`) already present.

```bash
git clone <this repo> ~/safeilosa-hardware
cd ~/safeilosa-hardware/ros1_ws
catkin_make
source devel/setup.bash
export SAFEILOSA_REPO_ROOT=~/safeilosa-hardware
```

`SAFEILOSA_REPO_ROOT` matters: catkin installs the wrapper scripts outside the
source tree, so the tools locate the repository through this variable.

Python side: NumPy, SciPy, scikit-learn, `quaternion`, `pynput`. GP pickles are
version-locked — the tested environment is Python 3.10 with NumPy 1.24.3, SciPy
1.10.1, scikit-learn 1.2.0, and the live runner refuses to load a bundle
trained under a different scikit-learn.

## Verify before touching the robot

```bash
rosrun safeilosa_hardware_experiments check_torque_stream \
  --duration 5 --minimum-rate-hz 900
```

Must print `PASS`. It checks the message imports (workspace rebuilt), the rate,
that `tau_task + tau_bias == tau_d_unsaturated`, and Jacobian rank.

## Safety

**Collision thresholds ship wrong for this experiment.**
`franka_control_node.yaml` sets every torque threshold to `100.0` Nm, but the
Panda's real joint limits are 87/87/87/87/**12/12/12** Nm — the thresholds
exceed the actual limits on all seven joints, 8x on the wrist, so collision
reflexes will effectively never fire. Fine for gentle kinesthetic work;
**not** fine for an experiment that deliberately approaches torque limits, and
the uncertified arm has no governor. Lower them, at minimum joints 5-7, first.

Escape aborts the control loop; the hardware e-stop is the real stop. Run free
space before contact.

## Experiment 1

Full protocol, statistics rationale and troubleshooting:
**[experiments/hardware/EXPERIMENT1.md](experiments/hardware/EXPERIMENT1.md)**

```bash
rosrun safeilosa_hardware_experiments run_paired_execution plan \
  --session /abs/path/hardware_runs/<session> \
  --experiment-root /abs/path/experiment1/<task> --seed 20260910

rosrun safeilosa_hardware_experiments run_paired_execution run \
  --experiment-root /abs/path/experiment1/<task>

rosrun safeilosa_hardware_experiments analyze_paired_execution \
  --experiment-root /abs/path/experiment1/<task>
```

Both arms execute on the robot over the same recorded correction stream.
Because GP updates are applied at each transaction's *recorded* `x_m` rather
than wherever the arm happens to be, the learned intent is byte-identical
across arms — and each trial records a SHA-256 fingerprint of the GP arrays so
that is **verified**, not assumed. Pairs whose fingerprints disagree are
excluded from the analysis.

## Tests

Run away from the robot; no ROS required.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest experiments/hardware -q
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is needed wherever ROS 2 is also installed:
its `launch_testing` plugin breaks pytest collection.
