# Full-rate joint-torque telemetry for Safe-ILoSA certificate verification.
#
# Published at the controller rate (1 kHz, optionally decimated) by
# CartesianVariableImpedanceController.  Every field is captured inside the
# same update() tick, so the Jacobian, the error, the wrench and the torques
# are mutually consistent and can be replayed offline without re-deriving a
# kinematic model.
#
# Sign and frame conventions follow libfranka: torques are link-side in Nm,
# the Jacobian is the zero-Jacobian of the end effector expressed in the base
# frame, and wrenches are (force xyz, torque xyz) in the base frame.

std_msgs/Header header

# --- measured robot state -------------------------------------------------
float64[7] q                      # joint position [rad]
float64[7] dq                     # joint velocity [rad/s]
float64[7] tau_J                  # measured link-side torque [Nm]
float64[7] tau_J_d                # previous commanded torque reported by the robot [Nm]
float64[7] tau_ext_hat_filtered   # estimated external joint torque [Nm]

# --- commanded torque, before and after the rate limiter ------------------
# tau_d_unsaturated is what the impedance law asked for; tau_d_commanded is
# what was actually written to the joint handles.  Their difference is the
# ground-truth record of a saturation event.
float64[7] tau_d_unsaturated      # [Nm]
float64[7] tau_d_commanded        # [Nm]

# --- decomposition used by the certificate-aware torque governor ----------
# tau_task is the Cartesian impedance term the governor is allowed to scale,
# tau_bias is everything else (nullspace, coriolis, joint-limit, damping,
# vibration).  tau_d_unsaturated == tau_task + tau_bias by construction.
float64[7] tau_task               # [Nm]
float64[7] tau_bias               # [Nm]

# --- the limits the saturation metrics are measured against ---------------
float64[7] tau_limit              # absolute per-joint torque limit [Nm]
float64[7] tau_rate_limit         # per-joint torque-rate limit [Nm per tick]

# --- task-space quantities ------------------------------------------------
float64[42] jacobian              # 6x7 zero Jacobian, column-major (libfranka order)
float64[6]  cartesian_error       # pose error after the delta clamp (pos xyz, ori xyz)
float64[6]  cartesian_velocity    # J*dq
float64[6]  wrench_ext            # low-pass filtered external wrench
float64[6]  cartesian_stiffness   # diag of the executed Cartesian stiffness
float64[6]  cartesian_damping     # diag of the executed Cartesian damping

# --- rigid-body model at this configuration ------------------------------
# Needed to recover the shaped inertia the certificate is stated over: the
# task-space inertia is Lambda = (J M^-1 J^T)^-1.  Without M the offline
# replay has to assume H = I, and Assumption 1 (constant shaped inertia),
# which the paper calls its irreducible assumption, cannot be checked at all.
float64[49] mass                  # 7x7 joint-space mass matrix, column-major
float64[7]  coriolis              # coriolis/centrifugal torque [Nm]
float64[7]  gravity               # gravity torque [Nm]

# --- saturation flags for this tick --------------------------------------
bool rate_saturated               # the rate limiter altered at least one joint
bool limit_saturated              # at least one joint reached its absolute limit
float64 max_torque_utilisation    # max_i |tau_d_commanded_i| / tau_limit_i

# Which execution layer commanded the impedance for this tick, echoed from the
# last CartesianImpedanceCommand.  Stamping it into the telemetry itself means
# a paired trial cannot be mislabelled by a bookkeeping error in a separate log.
uint8 execution_layer             # 0 = uncertified (ILoSA), 1 = certified
