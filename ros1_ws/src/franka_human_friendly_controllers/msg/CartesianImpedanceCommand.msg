# Direct Cartesian impedance command for certified execution.
#
# The dynamic_reconfigure path cannot serve Experiment 1 for two reasons:
#
#  1. It exposes stiffness only.  Damping is derived inside the controller as
#     D = 2*sqrt(K) (double-critical).  The certificate-aware governor
#     contracts the DAMPING slack, D_beta = alpha*H + beta*S_D*S_D^T, so with
#     damping hard-wired to stiffness there is nothing for beta to act on and
#     the governor cannot be realised on hardware at all.
#
#  2. Each update_configuration() is a blocking service round-trip, and
#     Panda.set_stiffness() issues seven of them per control step.  At a
#     nominal 100 Hz that is 700 service calls per second.
#
# This message carries stiffness and damping together over a plain topic, so
# one publish per control step sets the full impedance.  Publish it at the
# control rate; the controller filters towards these targets exactly as it
# does for the dynamic_reconfigure targets, so the two paths are otherwise
# equivalent.

std_msgs/Header header

float64[6] stiffness        # diag of the Cartesian stiffness (x y z, rx ry rz)
float64[6] damping          # diag of the Cartesian damping, INDEPENDENT of stiffness
float64 nullspace_stiffness

# Bookkeeping echoed into the telemetry so an offline analysis can tell which
# execution layer produced a command without trusting a separate log.
# 0 = uncertified (ILoSA), 1 = certified (Safe-ILoSA).
uint8 execution_layer
uint8 EXECUTION_LAYER_UNCERTIFIED=0
uint8 EXECUTION_LAYER_CERTIFIED=1
