"""
Authors: Giovanni Franzese & Anna Mészáros, May 2022
Email: g.franzese@tudelft.nl
Cognitive Robotics, TU Delft
This code is part of TERI (TEaching Robots Interactively) project
"""
#!/usr/bin/env python
import rospy
import math
import numpy as np
import time
import quaternion
from sensor_msgs.msg import JointState, Joy
from geometry_msgs.msg import Point, WrenchStamped, PoseStamped, Vector3
from franka_gripper.msg import GraspActionGoal, HomingActionGoal, StopActionGoal, MoveActionGoal
from std_msgs.msg import Float32MultiArray
from visualization_msgs.msg import Marker
from sys import exit
import dynamic_reconfigure.client

from pynput.keyboard import Listener, Key

from ILoSA.torque_telemetry import TorqueTelemetry, TELEMETRY_AVAILABLE

class Panda():

    def __init__(self):
        super(Panda,self).__init__()
        self.K_ori  = 30.0
        self.K_cart = 600.0
        self.K_null = 10.0

        self.start = True
        self.end = False

        # Full-rate joint-torque telemetry.  Recorded alongside the kinematic
        # demonstration so a session can support the actuator-feasibility
        # claims; see ILoSA/torque_telemetry.py for why it does not simply
        # sample torque on the 10 Hz recording loop.
        self.torque_telemetry = None
        self.recorded_torque = {}
        
        self.move_command=MoveActionGoal()
        self.grasp_command = GraspActionGoal()
        self.home_command = HomingActionGoal()
        self.stop_command = StopActionGoal()
        self.gripper_width = 0
        self.move_command.goal.speed=1
        self.grasp_command.goal.epsilon.inner = 0.1
        self.grasp_command.goal.epsilon.outer = 0.1
        self.grasp_command.goal.speed = 0.1
        self.grasp_command.goal.force = 5
        self.grasp_command.goal.width = 1
        # Start keyboard listener
        self.listener = Listener(on_press=self._on_press)
        self.listener.start()

    def _on_press(self, key):
        # This function runs on the background and checks if a keyboard key was pressed
        if key == Key.esc:
            self.end = True

    def ee_pose_callback(self, data):
        self.cart_pos = np.array([data.pose.position.x, data.pose.position.y, data.pose.position.z])
        self.cart_ori = np.array([data.pose.orientation.w, data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z])

    # joint angle subscriber
    def joint_callback(self, data):
        self.joint_pos = np.array(data.position[0:7])


    # gripper state subscriber
    def gripper_callback(self, data):
        self.gripper_pos = np.array(data.position[7]+data.position[8])


    # spacemouse joystick subscriber
    def teleop_callback(self, data):
        self.feedback = np.array([data.x, data.y, data.z])


    # spacemouse buttons subscriber
    def btns_callback(self, data):
        self.left_btn = data.buttons[0]
        self.right_btn = data.buttons[1]

    def move_gripper(self,width):
        self.move_command.goal.width=width
        self.move_pub.publish(self.move_command)

    def grasp_gripper(self, width):
        if width < 0.07 and self.grasp_command.goal.width != 0:
            self.grasp_command.goal.width = 0
            self.grasp_pub.publish(self.grasp_command)

        elif width > 0.07 and self.grasp_command.goal.width != 1:
            self.grasp_command.goal.width = 1
            self.grasp_pub.publish(self.grasp_command)

    def home_gripper(self):
        self.homing_pub.publish(self.home_command)

    def stop_gripper(self):
        self.stop_pub.publish(self.stop_command)    

    def connect_ROS(self, use_dynamic_reconfigure=True, record_torque=True):

        rospy.Subscriber("/cartesian_pose", PoseStamped, self.ee_pose_callback)
        rospy.Subscriber(
            "/franka_state_controller/O_T_EE",
            PoseStamped,
            self.ee_pose_callback,
            queue_size=1,
        )
        rospy.Subscriber("/spacenav/offset", Vector3, self.teleop_callback)
        rospy.Subscriber("/spacenav/joy", Joy, self.btns_callback)
        rospy.Subscriber("/joint_states", JointState, self.joint_callback)
        rospy.Subscriber("/joint_states", JointState, self.gripper_callback)

        self.goal_pub  = rospy.Publisher('/equilibrium_pose', PoseStamped, queue_size=0)
        self.configuration_pub = rospy.Publisher("/equilibrium_configuration",Float32MultiArray, queue_size=0)
        self.grasp_pub = rospy.Publisher("/franka_gripper/grasp/goal", GraspActionGoal,
                                           queue_size=0)
        self.move_pub = rospy.Publisher("/franka_gripper/move/goal", MoveActionGoal,
                                           queue_size=0)
        self.homing_pub = rospy.Publisher("/franka_gripper/homing/goal", HomingActionGoal,
                                          queue_size=0)
        self.stop_pub = rospy.Publisher("/franka_gripper/stop/goal", StopActionGoal,
                                          queue_size=0)
        self.stiff_ori_pub = rospy.Publisher('/stiffness_rotation', PoseStamped, queue_size=0)
        self.ellipse_pub = rospy.Publisher('/stiffness_ellipsoid', Marker, queue_size=0)

        self.set_K = (
            dynamic_reconfigure.client.Client(
                '/dynamic_reconfigure_compliance_param_node',
                config_callback=None,
            )
            if use_dynamic_reconfigure
            else None
        )

        if record_torque:
            self.connect_torque_telemetry()

    def connect_torque_telemetry(self, timeout_s=5.0, required=False):
        """Subscribe to /certified_torque_state and confirm it is alive.

        Returns True when the stream is up.  ``required=True`` turns a missing
        stream into an error instead of a warning, which is what a data
        collection run should use: a silently kinematics-only session is the
        exact failure this telemetry exists to prevent.
        """
        if not TELEMETRY_AVAILABLE:
            message = (
                "CertifiedTorqueState message is unavailable; rebuild and "
                "re-source the ROS1 workspace to record joint torques"
            )
            if required:
                raise RuntimeError(message)
            rospy.logwarn(message)
            return False
        if self.torque_telemetry is None:
            self.torque_telemetry = TorqueTelemetry()
            self.torque_telemetry.connect()
        if self.torque_telemetry.wait_for_stream(timeout_s):
            return True
        message = (
            "no message on {} after {:.1f}s; is the cartesian variable "
            "impedance controller running with publish_certified_torque "
            "enabled?".format(self.torque_telemetry.topic, timeout_s)
        )
        if required:
            raise RuntimeError(message)
        rospy.logwarn(message)
        return False

    def set_stiffness(self,pos_stiff,rot_stiff,null_stiff):
        if self.set_K is None:
            return
        self.set_K.update_configuration({"translational_stiffness_X": pos_stiff[0]})
        self.set_K.update_configuration({"translational_stiffness_Y": pos_stiff[1]})
        self.set_K.update_configuration({"translational_stiffness_Z": pos_stiff[2]})
        self.set_K.update_configuration({"rotational_stiffness_X": rot_stiff[0]}) 
        self.set_K.update_configuration({"rotational_stiffness_Y": rot_stiff[1]}) 
        self.set_K.update_configuration({"rotational_stiffness_Z": rot_stiff[2]})
        self.set_K.update_configuration({"nullspace_stiffness": null_stiff[0] }) 


    def set_attractor(self,pos,quat):
        goal = PoseStamped()
        goal.header.seq = 1
        goal.header.stamp = rospy.Time.now()
        goal.header.frame_id = "map"
        goal.pose.position.x = pos[0]
        goal.pose.position.y = pos[1]
        goal.pose.position.z = pos[2]

        goal.pose.orientation.w = quat[0]
        goal.pose.orientation.x = quat[1]
        goal.pose.orientation.y = quat[2]
        goal.pose.orientation.z = quat[3]
        

        self.goal_pub.publish(goal)

    def set_stiffness_ori(self,quat):

        goal = PoseStamped()
        goal.header.seq = 1
        goal.header.stamp = rospy.Time.now()
        goal.header.frame_id = "map"
        goal.pose.position.x = 0.0
        goal.pose.position.y = 0.0
        goal.pose.position.z = 0.0

        goal.pose.orientation.w = quat[0]
        goal.pose.orientation.x = quat[1]
        goal.pose.orientation.y = quat[2]
        goal.pose.orientation.z = quat[3]
        

        self.stiff_ori_pub.publish(goal)

    def visualize_stiffness_ellipsoid(self,stiff, quat):
            marker = Marker()
            marker.header.frame_id = "panda_hand"
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            # stiff=stiff/1000
            stiff = [x / 1000 for x in stiff]
            marker.scale = Vector3(stiff[0], stiff[1], stiff[2])  # Dimensions of the ellipsoid
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 0.8

            # Set the position and orientation of the ellipsoid
            marker.pose.position.x = 0.0
            marker.pose.position.y = 0.0
            marker.pose.position.z = 0.0
            marker.pose.orientation.x = quat[1]
            marker.pose.orientation.y = quat[2]
            marker.pose.orientation.z = quat[3]
            marker.pose.orientation.w = quat[0]


            # Publish the marker
            self.ellipse_pub.publish(marker)    


    def set_configuration(self,joint):
        joint_des=Float32MultiArray()
        joint_des.data= np.array(joint).astype(np.float32)
        self.configuration_pub.publish(joint_des)


    def go_to_pose(self, goal_pose):

        r=rospy.Rate(100)
        # the goal pose should be of type PoseStamped. E.g. goal_pose=PoseStampled()
        start = self.cart_pos
        start_ori=self.cart_ori
        goal_=np.array([goal_pose.pose.position.x, goal_pose.pose.position.y, goal_pose.pose.position.z])
        # interpolate from start to goal with attractor distance of approx 1 mm
        squared_dist = np.sum(np.subtract(start, goal_)**2, axis=0)
        dist = np.sqrt(squared_dist)
        interp_dist = 0.001  # [m]
        step_num_lin = math.floor(dist / interp_dist)    
        
        q_start=np.quaternion(start_ori[0], start_ori[1], start_ori[2], start_ori[3])
        q_goal=np.quaternion(goal_pose.pose.orientation.w, goal_pose.pose.orientation.x, goal_pose.pose.orientation.y, goal_pose.pose.orientation.z)
        inner_prod=q_start.x*q_goal.x+q_start.y*q_goal.y+q_start.z*q_goal.z+q_start.w*q_goal.w
        if inner_prod < 0:
            q_start.x=-q_start.x
            q_start.y=-q_start.y
            q_start.z=-q_start.z
            q_start.w=-q_start.w
        inner_prod=q_start.x*q_goal.x+q_start.y*q_goal.y+q_start.z*q_goal.z+q_start.w*q_goal.w
        theta= np.arccos(np.abs(inner_prod))
        # print(theta)
        interp_dist_polar = 0.001 
        step_num_polar = math.floor(theta / interp_dist_polar)
        
        step_num=np.max([step_num_polar,step_num_lin])

        x = np.linspace(start[0], goal_pose.pose.position.x, step_num)
        y = np.linspace(start[1], goal_pose.pose.position.y, step_num)
        z = np.linspace(start[2], goal_pose.pose.position.z, step_num)
        
        goal = PoseStamped()
        
        goal.pose.position.x = x[0]
        goal.pose.position.y = y[0]
        goal.pose.position.z = z[0]
        
        
        quat=np.slerp_vectorized(q_start, q_goal, 0.0)
        goal.pose.orientation.x = quat.x
        goal.pose.orientation.y = quat.y
        goal.pose.orientation.z = quat.z
        goal.pose.orientation.w = quat.w

        self.goal_pub.publish(goal)

        pos_stiff=[self.K_cart, self.K_cart, self.K_cart]
        rot_stiff=[self.K_ori, self.K_ori, self.K_ori]
        null_stiff=[0]
        self.set_stiffness(pos_stiff, rot_stiff, null_stiff)
        self.set_stiffness(pos_stiff, rot_stiff, null_stiff)

        goal = PoseStamped()
        for i in range(step_num):
            now = time.time()         
            goal.header.seq = 1
            goal.header.stamp = rospy.Time.now()
            goal.header.frame_id = "map"

            goal.pose.position.x = x[i]
            goal.pose.position.y = y[i]
            goal.pose.position.z = z[i]
            quat=np.slerp_vectorized(q_start, q_goal, i/step_num)
            #print("quat", quat) 
            goal.pose.orientation.x = quat.x
            goal.pose.orientation.y = quat.y
            goal.pose.orientation.z = quat.z
            goal.pose.orientation.w = quat.w
            self.goal_pub.publish(goal)
            r.sleep()   

        
    def Kinesthetic_Demonstration(self, trigger=0.005): 
        self.Passive()

        self.end = False
        init_pos = self.cart_pos
        vel = 0
        print("Move robot to start recording.")
        while vel < trigger:
            vel = math.sqrt((self.cart_pos[0]-init_pos[0])**2 + (self.cart_pos[1]-init_pos[1])**2 + (self.cart_pos[2]-init_pos[2])**2)

        print("Recording started. Press Esc to stop.")

        self.recorded_traj = self.cart_pos.reshape(1,3)
        self.recorded_ori  = self.cart_ori.reshape(1,4)
        self.recorded_joint= self.joint_pos.reshape(1,7)
        self.recorded_gripper= self.gripper_pos.reshape(1,1)
        # Keep both clocks so a saved demonstration can be audited and replayed
        # independently of the ROS process that created it.
        self.recorded_time_monotonic = np.asarray([time.monotonic()])
        self.recorded_time_ros = np.asarray([rospy.Time.now().to_sec()])
        # The torque stream is buffered on the subscriber thread at the full
        # controller rate; sampling it on this loop would alias away the
        # millisecond saturation events the governor is judged on.
        aligned_rows = [self._torque_row()]
        self._start_torque_capture()
        while not self.end:

            self.recorded_traj = np.vstack([self.recorded_traj, self.cart_pos])
            self.recorded_ori  = np.vstack([self.recorded_ori,  self.cart_ori])
            self.recorded_joint = np.vstack([self.recorded_joint, self.joint_pos])
            self.recorded_gripper = np.vstack([self.recorded_gripper, self.gripper_pos])
            self.recorded_time_monotonic = np.append(
                self.recorded_time_monotonic, time.monotonic()
            )
            self.recorded_time_ros = np.append(
                self.recorded_time_ros, rospy.Time.now().to_sec()
            )
            aligned_rows.append(self._torque_row())

            self.r_rec.sleep()

        self.recorded_torque = self._stop_torque_capture(aligned_rows)

    # -- torque telemetry helpers -----------------------------------------

    def _torque_row(self):
        """Latest torque sample, or NaNs when the stream is unavailable."""
        if self.torque_telemetry is None:
            return None
        return self.torque_telemetry.latest_row()

    def _start_torque_capture(self):
        if self.torque_telemetry is not None:
            self.torque_telemetry.start()

    def _stop_torque_capture(self, aligned_rows=None):
        """Close a capture window and return arrays ready for ``np.savez``.

        Produces two groups.  ``torque_*`` is the full-rate stream with its own
        time base, which the saturation and certificate metrics are computed
        from.  ``sampled_torque_*`` is one torque sample per kinematic sample,
        which exists so the two streams can be checked against each other and
        so per-sample plots line up without interpolation.
        """
        from ILoSA.torque_telemetry import unpack_rows

        if self.torque_telemetry is None:
            return {}
        self.torque_telemetry.stop()
        arrays = self.torque_telemetry.unpack(prefix="torque_")
        if aligned_rows is not None and any(row is not None for row in aligned_rows):
            width = len(next(row for row in aligned_rows if row is not None))
            filled = [
                row if row is not None else np.full(width, np.nan)
                for row in aligned_rows
            ]
            arrays.update(
                unpack_rows(np.vstack(filled), prefix="sampled_torque_")
            )
        if self.torque_telemetry.tau_limit is not None:
            arrays["torque_tau_limit_nm"] = self.torque_telemetry.tau_limit
            arrays["torque_tau_rate_limit_nm"] = self.torque_telemetry.tau_rate_limit
        if self.torque_telemetry.overflowed:
            rospy.logerr(
                "torque telemetry buffer overflowed; the recorded stream is truncated"
            )
        return arrays



    def Passive(self):
        pos_stiff=[0.0,0.0,0.0]
        rot_stiff=[0.0 , 0.0, 0.0] 
        null_stiff=[0.0]
        self.set_stiffness(pos_stiff, rot_stiff, null_stiff)
