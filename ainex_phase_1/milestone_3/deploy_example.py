#!/usr/bin/env python3
"""
Example Deployment Script for Real Ainex Robot

This is a reference implementation showing how to:
1. Load the trained policy
2. Build observations from real sensors
3. Run inference and send commands

This script is meant to run on the Raspberry Pi.

Author: Ainex Project
"""

import time
import numpy as np

# Placeholder imports - replace with actual hardware interfaces
# from ainex_sdk.imu import get_data as get_imu_data
# from ainex_sdk.hiwonder_servo_controller import ServoController

from kinematics import LegOdometry
from observation_builder import ObservationBuilder


class AinexPolicyRunner:
    """
    Runs the trained walking policy on the real robot.
    """
    
    def __init__(self, 
                 policy_path: str,
                 control_freq: float = 50.0,
                 use_leg_odometry: bool = True):
        """
        Initialize policy runner.
        
        Args:
            policy_path: Path to trained policy (ONNX or PyTorch)
            control_freq: Control frequency in Hz
            use_leg_odometry: Whether to use leg odometry for velocity
        """
        self.control_freq = control_freq
        self.dt = 1.0 / control_freq
        
        # Load policy
        self.policy = self._load_policy(policy_path)
        
        # Initialize observation builder
        self.obs_builder = ObservationBuilder(use_leg_odometry=use_leg_odometry)
        
        # Command buffer
        self.commands = np.zeros(3)  # [vx, vy, yaw_rate]
        
        # Joint names (matching training order)
        self.leg_joint_names = [
            'l_hip_yaw', 'r_hip_yaw',
            'l_hip_roll', 'r_hip_roll', 
            'l_hip_pitch', 'r_hip_pitch',
            'l_knee', 'r_knee',
            'l_ank_pitch', 'r_ank_pitch',
            'l_ank_roll', 'r_ank_roll'
        ]
        
        self.arm_joint_names = [
            'l_sho_pitch', 'r_sho_pitch',
            'l_sho_roll', 'r_sho_roll',
            'l_el_pitch', 'r_el_pitch',
            'l_el_yaw', 'r_el_yaw'
        ]
        
        print(f"[PolicyRunner] Initialized at {control_freq}Hz")
    
    def _load_policy(self, policy_path: str):
        """
        Load trained policy model.
        
        For real deployment, use ONNX Runtime for efficiency:
        ```python
        import onnxruntime as ort
        session = ort.InferenceSession(policy_path)
        return session
        ```
        
        For PyTorch:
        ```python
        import torch
        model = torch.jit.load(policy_path)
        model.eval()
        return model
        ```
        """
        print(f"[PolicyRunner] Loading policy from: {policy_path}")
        # Placeholder - return None for now
        return None
    
    def _get_imu_data(self):
        """
        Read IMU data from ICM20948.
        
        Returns:
            (ax, ay, az, gx, gy, gz): Accelerometer and gyroscope data
        """
        # Placeholder - replace with actual IMU reading
        # from ainex_sdk.imu import get_data
        # mag, acc_gyro = get_data()
        # return acc_gyro  # (ax, ay, az, gx, gy, gz)
        
        # Simulated standing still
        return (0.0, 0.0, -9.81, 0.0, 0.0, 0.0)
    
    def _get_joint_positions(self):
        """
        Read joint positions from servo encoders.
        
        Returns:
            Dict mapping joint names to positions (radians)
        """
        # Placeholder - replace with actual servo reading
        # from ainex_sdk.hiwonder_servo_controller import ServoController
        # controller = ServoController()
        # positions = controller.get_all_positions()
        # return {name: pos_to_rad(positions[name]) for name in joint_names}
        
        # Simulated zero positions
        all_joints = self.leg_joint_names + self.arm_joint_names
        return {name: 0.0 for name in all_joints}
    
    def _detect_foot_contact(self):
        """
        Detect foot contact.
        
        Options:
        1. Force sensing resistors (FSR) under feet
        2. Current sensing on ankle servos
        3. Assume both feet in contact (simplest)
        
        Returns:
            (left_contact, right_contact): Boolean contact states
        """
        # Simple assumption: both feet in contact
        # For better accuracy, add contact sensors
        return True, True
    
    def _send_joint_commands(self, actions: np.ndarray):
        """
        Send joint position commands to servos.
        
        Args:
            actions: 12 action values (leg joint position targets)
        """
        # Placeholder - replace with actual servo commands
        # from ainex_sdk.hiwonder_servo_controller import ServoController
        # controller = ServoController()
        # for i, name in enumerate(self.leg_joint_names):
        #     controller.set_position(name, actions[i])
        
        print(f"[Commands] {np.array2string(actions, precision=2)}")
    
    def _policy_inference(self, observation: np.ndarray) -> np.ndarray:
        """
        Run policy inference.
        
        Args:
            observation: 56-dim observation vector
            
        Returns:
            actions: 12-dim action vector
        """
        if self.policy is None:
            # Placeholder - return zero actions
            return np.zeros(12)
        
        # ONNX Runtime:
        # outputs = self.policy.run(None, {'obs': observation[np.newaxis, :]})
        # return outputs[0][0]
        
        # PyTorch:
        # with torch.no_grad():
        #     obs_tensor = torch.from_numpy(observation).float().unsqueeze(0)
        #     actions = self.policy(obs_tensor).numpy()[0]
        # return actions
        
        return np.zeros(12)
    
    def set_commands(self, vx: float = 0.0, vy: float = 0.0, yaw: float = 0.0):
        """Set velocity commands."""
        self.commands = np.array([vx, vy, yaw])
    
    def step(self, current_time: float) -> np.ndarray:
        """
        Execute one control step.
        
        Args:
            current_time: Current time in seconds
            
        Returns:
            actions: Joint position actions
        """
        # 1. Read sensors
        imu_data = self._get_imu_data()
        joint_positions = self._get_joint_positions()
        left_contact, right_contact = self._detect_foot_contact()
        
        # 2. Build observation
        observation = self.obs_builder.build(
            imu_data=imu_data,
            joint_positions=joint_positions,
            commands=self.commands,
            left_contact=left_contact,
            right_contact=right_contact,
            current_time=current_time
        )
        
        # 3. Run policy
        actions = self._policy_inference(observation)
        
        # 4. Send commands
        self._send_joint_commands(actions)
        
        # 5. Update action history
        self.obs_builder.update_prev_actions(actions)
        
        return actions
    
    def run(self, duration: float = 10.0):
        """
        Run control loop for specified duration.
        
        Args:
            duration: How long to run (seconds)
        """
        print(f"[PolicyRunner] Starting control loop for {duration}s...")
        
        start_time = time.time()
        step_count = 0
        
        try:
            while (time.time() - start_time) < duration:
                loop_start = time.time()
                current_time = loop_start - start_time
                
                # Execute control step
                self.step(current_time)
                step_count += 1
                
                # Sleep to maintain control frequency
                elapsed = time.time() - loop_start
                sleep_time = self.dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    print(f"[Warning] Control loop overrun: {elapsed*1000:.1f}ms > {self.dt*1000:.1f}ms")
                    
        except KeyboardInterrupt:
            print("\n[PolicyRunner] Interrupted by user")
        
        actual_freq = step_count / (time.time() - start_time)
        print(f"[PolicyRunner] Stopped. Executed {step_count} steps at {actual_freq:.1f}Hz")


def main():
    """Example usage."""
    print("="*60)
    print("  AINEX POLICY DEPLOYMENT EXAMPLE")
    print("="*60)
    
    # This is a conceptual example - replace with actual paths
    policy_path = "path/to/trained_policy.onnx"
    
    # Create runner
    runner = AinexPolicyRunner(
        policy_path=policy_path,
        control_freq=50.0,
        use_leg_odometry=True
    )
    
    # Set velocity commands (m/s, m/s, rad/s)
    runner.set_commands(vx=0.1, vy=0.0, yaw=0.0)  # Walk forward slowly
    
    # Run for 5 seconds (demo)
    runner.run(duration=5.0)


if __name__ == "__main__":
    main()


