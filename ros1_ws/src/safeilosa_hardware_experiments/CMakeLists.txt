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
  scripts/_entrypoint.py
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

install(DIRECTORY config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
