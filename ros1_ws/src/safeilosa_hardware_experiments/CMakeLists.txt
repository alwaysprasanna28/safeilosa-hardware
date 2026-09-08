cmake_minimum_required(VERSION 3.0.2)
project(safeilosa_hardware_experiments)

find_package(catkin REQUIRED COMPONENTS
  rospy
  geometry_msgs
  sensor_msgs
  std_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/collect_demos
  scripts/dispatch_queue
  scripts/dispatch_corrections
  scripts/run_live_ilosa_corrections
  scripts/run_interactive_queue
  scripts/check_torque_stream
  scripts/torque_metrics
  scripts/run_paired_execution
  scripts/analyze_paired_execution
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# _entrypoint.py is a shared helper module (the scripts above do
# `from _entrypoint import run`), not a standalone program. Running it
# through catkin_install_python would generate the same devel-space relay
# wrapper as the scripts above, which exec()s the real file inside a local
# `context` dict instead of a real module -- `run` would never become an
# attribute of the imported `_entrypoint` module. Copy it in verbatim
# instead so the sibling import resolves to the real file.
configure_file(scripts/_entrypoint.py
  ${CATKIN_DEVEL_PREFIX}/${CATKIN_PACKAGE_BIN_DESTINATION}/_entrypoint.py
  COPYONLY
)
install(FILES scripts/_entrypoint.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
