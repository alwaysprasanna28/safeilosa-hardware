// Copyright (c) 2017 Franka Emika GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <controller_interface/multi_interface_controller.h>
#include <dynamic_reconfigure/server.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/WrenchStamped.h>
#include "std_msgs/MultiArrayLayout.h"
#include "std_msgs/MultiArrayDimension.h"
#include "std_msgs/Float32MultiArray.h"
#include "std_msgs/Float32.h"
#include "std_msgs/Bool.h"
#include <hardware_interface/joint_command_interface.h>
#include <hardware_interface/robot_hw.h>
#include <dynamic_reconfigure/Config.h>
#include <dynamic_reconfigure/DoubleParameter.h>
#include <ros/node_handle.h>
#include <ros/time.h>
#include <realtime_tools/realtime_publisher.h>
#include <Eigen/Dense>

#include <franka_human_friendly_controllers/CertifiedTorqueState.h>
#include <franka_human_friendly_controllers/CartesianImpedanceCommand.h>

#include <franka_human_friendly_controllers/compliance_paramConfig.h>
#include <franka_hw/franka_model_interface.h>
#include <franka_hw/franka_state_interface.h>

namespace franka_human_friendly_controllers {

class CartesianVariableImpedanceController : public controller_interface::MultiInterfaceController<
                                                franka_hw::FrankaModelInterface,
                                                hardware_interface::EffortJointInterface,
                                                franka_hw::FrankaStateInterface> {
 public:
  bool init(hardware_interface::RobotHW* robot_hw, ros::NodeHandle& node_handle) override;
  void starting(const ros::Time&) override;
  void update(const ros::Time&, const ros::Duration& period) override;
  virtual void loadModel();

 private:
  // Saturation
  Eigen::Matrix<double, 7, 1> saturateTorqueRate(
  const Eigen::Matrix<double, 7, 1>& tau_d_calculated,
  const Eigen::Matrix<double, 7, 1>& tau_J_d);  // NOLINT (readability-identifier-naming)

  double calculateTauJointLimit(double q_value, double threshold, double magnitude, double upper_bound, double lower_bound);

  // Populates and publishes one /certified_torque_state sample.  Called from
  // update() after the joint commands have already been written, so a dropped
  // publish never delays control.
  void publishCertifiedTorqueState(
      const franka::RobotState& robot_state,
      const Eigen::Ref<const Eigen::Matrix<double, 6, 7>>& jacobian,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& q,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& dq,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& tau_J_d,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& tau_ext,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& tau_task,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& tau_bias,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& tau_d_unsaturated,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& tau_d_commanded,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 7>>& mass,
      const Eigen::Ref<const Eigen::Matrix<double, 7, 1>>& coriolis,
      const std::array<double, 7>& gravity,
      const Eigen::Ref<const Eigen::Matrix<double, 6, 1>>& cartesian_error);
  virtual std::array<double, 42> get_jacobian(franka::RobotState robot_state);
  virtual double* get_fk(franka::RobotState robot_state);


  std::unique_ptr<franka_hw::FrankaStateHandle> state_handle_;
  std::unique_ptr<franka_hw::FrankaModelHandle> model_handle_;
  std::vector<hardware_interface::JointHandle> joint_handles_;

  double nullspace_stiffness_{0.0};
  double nullspace_stiffness_target_{0.0};
  double dt{0.001};
  double time_start;
  int alpha;
  int filter_step{0};
  int filter_step_;
  const double delta_tau_max_{1.0};
  // Panda link-side torque limits [Nm].  The rate limiter above bounds how
  // fast a command may change; these bound how large it may be.  Both are
  // reported so a saturation event can be attributed to the right mechanism.
  const std::array<double, 7> tau_limit_{{87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0}};
  double delta_lim_lin;
  double delta_lim_ori;
  Eigen::Matrix<double, 6, 6> cartesian_stiffness_;
  Eigen::Matrix<double, 6, 6> cartesian_damping_;
  Eigen::Matrix<double, 7, 1> q_d_nullspace_;
  Eigen::Matrix<double, 6, 6> cartesian_stiffness_target_;
  Eigen::Matrix<double, 6, 6> cartesian_damping_target_;
  double joint_default_damping_;
  double last_joint_default_damping_;
  Eigen::Matrix<double, 6, 1> force_torque;
  Eigen::Matrix<double, 6, 1> force_torque_old;
  Eigen::Matrix<float, 7, 1> stiff_;
  Eigen::Vector3d position_d_;
  Eigen::Quaterniond orientation_d_;

  double count_vibration{10000.0};
  double duration_vibration;
  bool vibrate= false;

  double joint_limits[7][2];

  // Dynamic reconfigure
  std::unique_ptr<dynamic_reconfigure::Server<franka_human_friendly_controllers::compliance_paramConfig>>
      dynamic_server_compliance_param_;
  ros::NodeHandle dynamic_reconfigure_compliance_param_node_;
  void complianceParamCallback(franka_human_friendly_controllers::compliance_paramConfig& config,
                               uint32_t level);

  // Equilibrium pose subscriber
  ros::Subscriber sub_equilibrium_pose_;
  void equilibriumPoseCallback(const geometry_msgs::PoseStampedConstPtr& msg);

  // Configuration pose subscriber
  ros::Subscriber sub_equilibrium_config_;
  void equilibriumConfigurationCallback( const std_msgs::Float32MultiArray::ConstPtr& joint);

  // Make the robot to vibrate in the end effector
  ros::Subscriber sub_vibration_;
  void equilibriumVibrationCallback(const std_msgs::Float32::ConstPtr& vibration_);

  // Direct stiffness+damping command.  Once a command has been received the
  // dynamic_reconfigure targets are ignored, so the two paths cannot fight
  // over the same targets mid-trial.
  ros::Subscriber sub_impedance_command_;
  void impedanceCommandCallback(
      const franka_human_friendly_controllers::CartesianImpedanceCommand::ConstPtr& command);
  bool impedance_command_active_{false};
  double last_impedance_command_time_{0.0};
  double impedance_command_timeout_{0.5};
  bool impedance_command_warned_{false};
  uint8_t active_execution_layer_{0};
  // Refuse commands outside these bounds rather than passing an operator
  // typo straight to the arm.
  double max_commanded_stiffness_{4000.0};
  double max_commanded_damping_{400.0};

  ros::Publisher pub_stiff_update_;

  ros::Publisher pub_cartesian_pose_;
  ros::Publisher pub_force_torque_;

  // Full-rate torque telemetry for offline certificate verification.  A
  // realtime publisher is used so a slow or absent subscriber can never block
  // the 1 kHz control loop; if the lock cannot be taken the sample is simply
  // dropped rather than delaying the joint command.
  std::unique_ptr<realtime_tools::RealtimePublisher<
      franka_human_friendly_controllers::CertifiedTorqueState>>
      pub_certified_torque_;
  int torque_publish_divider_{1};
  int torque_publish_counter_{0};
  bool publish_certified_torque_{true};

};


}  // namespace franka_human_friendly_controllers
