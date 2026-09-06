
"""
Authors: Giovanni Franzese & Anna Mészáros, May 2022
Email: g.franzese@tudelft.nl
Cognitive Robotics, TU Delft
This code is part of TERI (TEaching Robots Interactively) project
"""
#!/usr/bin/env python
import numpy as np
from ILoSA.gaussian_process import *
from ILoSA.panda import *
from ILoSA.utils import *
from ILoSA.data_prep import *
import pickle


class ILoSA(Panda):
   def __init__(self):
       super(ILoSA,self).__init__()
       self.rec_freq = 10  # [Hz]
       self.control_freq=100 # [Hz]
       # stiffness parameters
       self.K_min = 0.0
       self.K_max = 2000.0
       self.K_mean = 600
       self.dK_min = 0.0
       self.dK_max = self.K_max-self.K_mean
       self.K_null=5
       self.null_stiff=[0.0]
       # maximum attractor distance along each axis
       self.attractor_lim = 0.04
       self.scaling_factor=1
       self.scaling_factor_ns=1
       # user-provided teleoperation input
       self.feedback = [0, 0, 0]
       # uncertainty threshold at which new points are added
       self.theta = 0.4
       # uncertainty threshold at which stiffness is automatically reduced
       self.theta_stiffness = 0.99
       self.theta_nullspace= 0
       # training data initialisation
       self.training_traj = []
       self.training_delta = []
       self.training_dK = []
       self.nullspace_traj=[]
       self.nullspace_joints=[]
      
       # maximum force of the gradient
       self.max_grad_force = 20


       self.NullSpaceControl=None
       # Experiment 1 hooks.  ``execution_layer`` redirects the impedance
       # command through a certified (or explicitly uncertified) execution
       # layer instead of the dynamic_reconfigure path; ``ignore_live_feedback``
       # silences the SpaceMouse so a deterministic replay cannot be polluted
       # by a stray touch of the device.
       self.execution_layer = None
       self.ignore_live_feedback = False
       # Optional non-blocking hook used by the hardware experiment logger.
       # It is invoked immediately before an interactive GP update.  Callers
       # must only buffer in memory here; file/network work belongs outside the
       # 100 Hz control loop.
       self.correction_callback = None


       self.r_rec=rospy.Rate(self.rec_freq)
       self.r_control=rospy.Rate(self.control_freq)


   def Record_NullSpace(self):
       self.Kinesthetic_Demonstration()
       print('Recording ended.')
       save_demo = input("Do you want to keep this demonstration? [y/n] \n")
       save_demo = ''.join(ch for ch in save_demo.strip().lower() if ch.isalpha())


       if save_demo.startswith('y'):
           if len(self.nullspace_traj)==0:
               self.nullspace_traj=np.empty((0,3))
               self.nullspace_joints=np.empty((0,7))
           self.nullspace_traj=np.vstack([self.nullspace_traj,self.recorded_traj])
           self.nullspace_joints=np.vstack([self.nullspace_joints,self.recorded_joint])


           print("Demo Saved")
           return True
       print("Demo Discarded")
       return False


   def Record_Demonstration(self):
       self.Kinesthetic_Demonstration()
       print('Recording ended.')
       save_demo = input("Do you want to keep this demonstration? [y/n] \n")
       save_demo = ''.join(ch for ch in save_demo.strip().lower() if ch.isalpha())
       if save_demo.startswith('y'):
           if len(self.training_traj)==0:
               self.training_traj=np.empty((0,3))
               self.training_delta=np.empty((0,3))
               self.training_dK=np.empty((0,3))
               self.training_ori=np.empty((0,4))
               self.training_gripper=np.empty((0,1))


           self.training_traj=np.vstack([self.training_traj,self.recorded_traj])
           self.training_ori=np.vstack([self.training_ori,self.recorded_ori])
           self.training_gripper=np.vstack([self.training_gripper,self.recorded_gripper])


           self.training_stiff_ori=np.zeros_like(self.training_ori)
           self.training_stiff_ori[:,0]=1


           delta_x=resample(self.recorded_traj, step=2)
           self.training_delta=np.vstack([self.training_delta,delta_x])


           self.training_dK=np.vstack([self.training_dK,np.zeros(np.shape(self.recorded_traj))])
              
           print("Demo Saved")
           return True
       print("Demo Discarded")
       return False
  
   def go_to_start(self):
       print("Reset to the starting cartesian position")
       start = PoseStamped()
       self.home_gripper()


       start.pose.position.x = self.training_traj[0,0]
       start.pose.position.y = self.training_traj[0,1]
       start.pose.position.z = self.training_traj[0,2]
      
       start.pose.orientation.w = self.training_ori[0,0]
       start.pose.orientation.x = self.training_ori[0,1]
       start.pose.orientation.y = self.training_ori[0,2]
       start.pose.orientation.z = self.training_ori[0,3]
       self.go_to_pose(start)


   def Clear_Training_Data(self):
       self.training_traj = []
       self.training_ori  = []
       self.training_delta = []
       self.training_dK = []


   def save(self, data='last'):
       np.savez(str(pathlib.Path().resolve())+'/data/'+str(data)+'.npz',
       nullspace_traj=self.nullspace_traj,
       nullspace_joints=self.nullspace_joints,
       training_traj=self.training_traj,
       training_ori = self.training_ori,
       training_delta=self.training_delta,
       training_gripper=self.training_gripper,
       training_dK=self.training_dK)
       print(np.shape(self.training_ori))
       print(np.shape(self.training_traj)) 


   def load(self, file='last'):
       data =np.load(str(pathlib.Path().resolve())+'/data/'+str(file)+'.npz')


       self.nullspace_traj=data['nullspace_traj']
       self.nullspace_joints=data['nullspace_joints']
       self.training_traj=data['training_traj']
       self.training_ori=data['training_ori']
       self.training_delta=data['training_delta']
       self.training_dK=data['training_dK']
       self.training_gripper=data['training_gripper']
       self.nullspace_traj=self.nullspace_traj
       self.nullspace_joints=  self.nullspace_joints
       self.training_traj=self.training_traj
       self.training_ori=self.training_ori
       self.training_delta=self.training_delta
       self.training_dK=self.training_dK


   def Train_GPs(self):
       if len(self.training_traj)>0 and len(self.training_delta)>0:
           print("Training of Delta")
           kernel = C(constant_value = 0.01, constant_value_bounds=[0.0005, self.attractor_lim]) * RBF(length_scale=[0.1, 0.1, 0.1], length_scale_bounds=[0.025, 0.2]) + WhiteKernel(0.00025, [0.0001, 0.0005])
           self.Delta=InteractiveGP(X=self.training_traj, Y=self.training_delta, y_lim=[-self.attractor_lim, self.attractor_lim], kernel=kernel, n_restarts_optimizer=20)
           self.Delta.fit()
       else:
           raise TypeError("There are no data for learning a trajectory dynamical system")


       if len(self.training_traj)>0 and len(self.training_dK)>0:
           print("Training of Stiffness")
           self.Stiffness=InteractiveGP(X=self.training_traj, Y=self.training_dK, y_lim=[self.K_min, self.K_max], kernel=self.Delta.kernel_,optimizer=None)
           self.Stiffness.fit()
       else:
           raise TypeError("There are no data for learning a stiffness dynamical system")


       if len(self.nullspace_traj)>0 and len(self.nullspace_joints)>0:
           print("Training of Nullspace")
           kernel = C(constant_value = 0.1, constant_value_bounds=[0.0005, self.attractor_lim]) * RBF(length_scale=[0.1, 0.1, 0.1], length_scale_bounds=[0.025, 0.1]) + WhiteKernel(0.00025, [0.0001, 0.0005])
           self.NullSpaceControl=InteractiveGP(X=self.nullspace_traj, Y=self.nullspace_joints, y_lim=[-self.attractor_lim, self.attractor_lim], kernel=kernel, n_restarts_optimizer=20)
           self.NullSpaceControl.fit()
       else:
           print('No Null Space Control Policy Learned') 


   def update_GPs(self):
       if len(self.training_traj)>0 and len(self.training_delta)>0:
           self.Delta.upadate_model(X=self.training_traj, Y=self.training_delta)
           self.Stiffness.upadate_model(X=self.training_traj, Y=self.training_dK)


       if len(self.nullspace_traj)>0 and len(self.nullspace_joints)>0:
           self.NullSpaceControl.upadate_model(X=self.nullspace_traj, Y=self.nullspace_joints)




   def save_models(self):
       with open('models/delta.pkl','wb') as delta:
           pickle.dump(self.Delta,delta)
       with open('models/stiffness.pkl','wb') as stiffness:
           pickle.dump(self.Stiffness,stiffness)
       if self.NullSpaceControl:
           with open('models/nullspace.pkl','wb') as nullspace:
               pickle.dump(self.NullSpaceControl,nullspace)


   def load_models(self):
       try:
           with open('models/delta.pkl', 'rb') as delta:
               self.Delta = pickle.load(delta)
       except:
           print("No delta model saved")
       try:
           with open('models/stiffness.pkl', 'rb') as stiffness:
               self.Stiffness = pickle.load(stiffness)
       except:
           print("No stiffness model saved")
       try:
           with open('models/nullspace.pkl', 'rb') as nullspace:
               self.NullSpace = pickle.load(nullspace)
       except:
           print("No NullSpace model saved")


   def find_alpha(self):
       alpha=np.zeros(len(self.Delta.X))
       for i in range(len(self.Delta.X)):        
           pos= self.Delta.X[i,:]+self.Delta.length_scales
           dSigma_dx, dSigma_dy, dSigma_dz = self.Delta.var_gradient(pos.reshape(1,-1))                                                                                                                                                               
           alpha[i]=self.max_grad_force/ np.sqrt(dSigma_dx**2+dSigma_dy**2+dSigma_dz**2)
           self.alpha=np.min(alpha)


   def step(self):
       # read the actual position of the robot


       cart_pos=np.array(self.cart_pos).reshape(1,-1)
       # GP predictions Delta_x
       [self.delta, self.sigma, index_max_k_star]=self.Delta.predict(cart_pos)


       # GP prediction K stiffness
       [self.dK, _, _]=self.Stiffness.predict(cart_pos, return_std=False)


       self.delta = np.clip(self.delta[0], -self.attractor_lim, self.attractor_lim)


       self.dK = np.clip(self.dK[0], self.dK_min, self.dK_max)


       dSigma_dx, dSigma_dy, dSigma_dz = self.Delta.var_gradient(cart_pos)
      
       self.f_stable=-self.alpha*np.array([dSigma_dx, dSigma_dy, dSigma_dz])


       self.K_tot = np.clip(np.add(self.dK, self.K_mean), self.K_min, self.K_max)


      
       if (not self.ignore_live_feedback) and any(np.abs(np.array(self.feedback)) > 0.05): # this avoids to activate the feedback on noise joystick


           print("Received Feedback")
           delta_inc, dK_inc = Interpret_3D(feedback=self.feedback, delta=self.delta, K=self.K_tot, delta_lim=self.attractor_lim, K_mean=self.K_mean)
           print('delta_inc')
           print(delta_inc)
           print("dK_inc")
           print(dK_inc)
           is_uncertain=self.Delta.is_uncertain(theta=self.theta)
           if self.correction_callback is not None:
               try:
                   self.correction_callback(
                       {
                           "x_m": cart_pos[0].tolist(),
                           "delta_mean_before_m": np.asarray(self.delta).tolist(),
                           "stiffness_mean_before_n_per_m": np.asarray(self.dK).tolist(),
                           "sigma_before": float(np.asarray(self.sigma).item()),
                           "theta": float(self.theta),
                           "is_uncertain": bool(np.asarray(is_uncertain).item()),
                           "delta_increment_m": np.asarray(delta_inc).tolist(),
                           "stiffness_increment_n_per_m": np.asarray(dK_inc).tolist(),
                           # Anchors this correction in the execution torque
                           # stream, which has its own 1 kHz time base.
                           "control_step": int(getattr(self, "control_step", -1)),
                           "time_monotonic_s": time.monotonic(),
                           "time_ros_s": rospy.Time.now().to_sec(),
                       }
                   )
               except Exception as error:
                   # Logging must never disable the robot controller.
                   rospy.logerr("Safe-ILoSA correction logger error: %s", error)
           self.Delta.update_with_k(x=cart_pos, mu=self.delta, epsilon_mu=delta_inc, is_uncertain=is_uncertain)
           self.Stiffness.update_with_k(x=cart_pos, mu=self.dK, epsilon_mu=dK_inc, is_uncertain=is_uncertain)
  
      
       self.delta, self.K_tot = Force2Impedance(self.delta, self.K_tot, self.f_stable, self.attractor_lim)
       self.K_tot=[self.K_tot]
       K_ori_scaling=self.K_ori
       self.scaling_factor = (1- self.sigma / self.Delta.max_var) / (1 - self.theta_stiffness)
       if self.sigma / self.Delta.max_var > self.theta_stiffness:
           self.K_tot=self.K_tot*self.scaling_factor
           K_ori_scaling= self.K_ori*self.scaling_factor
       x_new = cart_pos[0][0] + self.delta[0] 
       y_new = cart_pos[0][1] + self.delta[1] 
       z_new = cart_pos[0][2] + self.delta[2] 


       quat_goal=self.training_ori[index_max_k_star,:]
       gripper_goal=self.training_gripper[index_max_k_star,0]


       quat_goal=slerp_sat(self.cart_ori, quat_goal, 0.1)


       pos_goal=[x_new, y_new, z_new]
       self.pos_goal = pos_goal
       self.set_attractor(pos_goal,quat_goal)
       #self.move_gripper(gripper_goal)
       self.grasp_gripper(gripper_goal)
      
       pos_stiff = [self.K_tot[0][0],self.K_tot[0][1],self.K_tot[0][2]]
       rot_stiff = [K_ori_scaling,K_ori_scaling,K_ori_scaling]
       if self.execution_layer is not None:
           # Both arms of Experiment 1 travel this path, so a difference
           # between them cannot be an artefact of the transport.
           null = self.null_stiff[0] if isinstance(self.null_stiff, (list, tuple, np.ndarray)) else self.null_stiff
           self.execution_layer.command(pos_stiff, K_ori_scaling, null)
       else:
           self.set_stiffness(pos_stiff, rot_stiff, self.null_stiff) #diagonal stiffness
       self.set_stiffness_ori(self.training_stiff_ori[index_max_k_star,:]) #rotation of the stiffness matrix
       self.visualize_stiffness_ellipsoid(pos_stiff,self.training_stiff_ori[index_max_k_star,:])




   def Replay_Control(self, total_steps, on_step=None):
       """Fixed-length execution with no human in the loop.

       ``on_step(index)`` runs after each control step, which is where a
       recorded correction is injected.  The ordering matters and mirrors the
       live loop: ``step()`` predicts and commands with the pre-correction GPs,
       then the correction lands, so it first influences the *next* step --
       exactly as it did when a human pressed the SpaceMouse during the
       original session.

       Escape still aborts, so the operator retains a software stop in
       addition to the hardware e-stop.
       """
       self.end = False
       self.execution_torque = {}
       aligned_rows = []
       self.control_step = 0
       self.ignore_live_feedback = True
       self._start_torque_capture()
       try:
           for index in range(int(total_steps)):
               if self.end or rospy.is_shutdown():
                   break
               if self.NullSpaceControl:
                   pos_goal = getattr(self, "pos_goal", self.cart_pos)
                   [self.equilibrium_configuration, self.sigma_null_space, _] = self.NullSpaceControl.predict(np.array(pos_goal).reshape(1,-1))
                   self.scaling_factor_ns = (1-self.sigma_null_space / self.NullSpaceControl.max_var) / (1 - self.theta_nullspace)
                   if self.sigma_null_space / self.NullSpaceControl.max_var > self.theta_nullspace:
                       self.null_stiff=self.K_null*self.scaling_factor_ns
                   else:
                       self.null_stiff=self.K_null
                   self.set_configuration(self.equilibrium_configuration[0])

               self.step()

               if on_step is not None:
                   on_step(index)

               aligned_rows.append(self._torque_row())
               self.control_step += 1
               self.r_control.sleep()
       finally:
           self.execution_torque = self._stop_torque_capture(aligned_rows)
           self.ignore_live_feedback = False
       return self.control_step

   def Interactive_Control(self):
       print("Press Esc to stop.")
       self.end=False
       # Capture the execution pass, not just the demonstration: the torque
       # governor and the wrench clamp only act while the controller is
       # driving the robot, so this is the window the actuator-feasibility
       # claims are actually measured over.
       self.execution_torque = {}
       aligned_rows = []
       self.control_step = 0
       self._start_torque_capture()
       try:
           while not self.end:
               if self.NullSpaceControl:
                   pos_goal = getattr(self, "pos_goal", self.cart_pos)
                   [self.equilibrium_configuration, self.sigma_null_space, _] = self.NullSpaceControl.predict(np.array(pos_goal).reshape(1,-1))
                   self.scaling_factor_ns = (1-self.sigma_null_space / self.NullSpaceControl.max_var) / (1 - self.theta_nullspace)

                   if self.sigma_null_space / self.NullSpaceControl.max_var > self.theta_nullspace:
                       self.null_stiff=self.K_null*self.scaling_factor_ns
                   else:
                       self.null_stiff=self.K_null
                   self.set_configuration(self.equilibrium_configuration[0])

               self.step()

               aligned_rows.append(self._torque_row())
               self.control_step += 1

               self.r_control.sleep()
       finally:
           # Esc, a controller fault, and a Python exception must all still
           # leave the captured window available to the caller.
           self.execution_torque = self._stop_torque_capture(aligned_rows)
