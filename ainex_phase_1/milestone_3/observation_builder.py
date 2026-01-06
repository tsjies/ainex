#!/usr/bin/env python3
"""
Observation Builder for Real Robot Deployment

Builds the 56-dimensional observation vector expected by the trained policy,
using real sensor data from the Ainex robot.

Sensors used:
- ICM20948 IMU: Accelerometer (gravity), Gyroscope (angular velocity)
- Servo encoders: Joint positions
- Leg odometry: Linear velocity estimate

Author: Ainex Project
"""

import numpy as np
from typing import Dict, Tuple, Optional

# Handle both package and direct imports
try:
    from .kinematics import LegOdometry
except ImportError:
    from kinematics import LegOdometry


class ObservationBuilder:
    """
    Build policy observations from real robot sensors.
    
    Observation layout (56 dimensions):
        [0:3]   - Base linear velocity (body frame)
        [3:6]   - Base angular velocity (body frame) 
        [6:9]   - Projected gravity vector
        [9:12]  - Velocity commands [vx, vy, yaw_rate]
        [12:24] - Leg joint positions (relative to default)
        [24:36] - Leg joint velocities
        [36:48] - Previous actions
        [48:56] - Arm joint positions (relative to default)
    """
    
    # Joint ordering (must match training environment)
    LEG_JOINTS = [
        'l_hip_yaw', 'r_hip_yaw',
        'l_hip_roll', 'r_hip_roll', 
        'l_hip_pitch', 'r_hip_pitch',
        'l_knee', 'r_knee',
        'l_ank_pitch', 'r_ank_pitch',
        'l_ank_roll', 'r_ank_roll'
    ]
    
    ARM_JOINTS = [
        'l_sho_pitch', 'r_sho_pitch',
        'l_sho_roll', 'r_sho_roll',
        'l_el_pitch', 'r_el_pitch',
        'l_el_yaw', 'r_el_yaw'
    ]
    
    # Default joint positions (radians) - standing pose
    DEFAULT_POSITIONS = {joint: 0.0 for joint in LEG_JOINTS + ARM_JOINTS}
    
    def __init__(self, use_leg_odometry: bool = True):
        """
        Initialize observation builder.
        
        Args:
            use_leg_odometry: If True, estimate velocity from leg kinematics.
                             If False, use IMU integration (less accurate).
        """
        self.use_leg_odometry = use_leg_odometry
        self.leg_odom = LegOdometry() if use_leg_odometry else None
        
        # State buffers
        self.prev_actions = np.zeros(12)
        self.prev_joint_pos = None
        self.prev_time = None
        
        # Velocity from IMU integration (fallback)
        self.imu_velocity = np.zeros(3)
        
        print(f"[ObservationBuilder] Initialized (leg_odometry={use_leg_odometry})")
    
    def build(self,
              imu_data: Tuple[float, ...],
              joint_positions: Dict[str, float],
              commands: np.ndarray,
              left_contact: bool = True,
              right_contact: bool = True,
              current_time: Optional[float] = None) -> np.ndarray:
        """
        Build observation vector from sensor data.
        
        Args:
            imu_data: (ax, ay, az, gx, gy, gz) - accelerometer and gyroscope
            joint_positions: Dict mapping joint names to positions (radians)
            commands: [vx_cmd, vy_cmd, yaw_rate_cmd]
            left_contact: True if left foot in contact
            right_contact: True if right foot in contact
            current_time: Current time (seconds) for velocity calculation
            
        Returns:
            obs: 56-dimensional observation vector
        """
        ax, ay, az, gx, gy, gz = imu_data
        
        # 1. Projected gravity (normalized accelerometer)
        gravity_raw = np.array([ax, ay, az])
        gravity_norm = np.linalg.norm(gravity_raw)
        if gravity_norm > 0.1:
            projected_gravity = gravity_raw / gravity_norm
        else:
            projected_gravity = np.array([0, 0, -1])  # Default if IMU error
        
        # 2. Angular velocity (from gyroscope, already in body frame)
        ang_vel = np.array([gx, gy, gz])
        
        # 3. Get leg joint positions in correct order
        leg_pos = self._get_leg_positions(joint_positions)
        
        # 4. Get arm joint positions
        arm_pos = self._get_arm_positions(joint_positions)
        
        # 5. Calculate joint velocities
        if self.prev_joint_pos is not None and current_time is not None and self.prev_time is not None:
            dt = current_time - self.prev_time
            if dt > 0:
                leg_vel = (leg_pos - self.prev_joint_pos) / dt
            else:
                leg_vel = np.zeros(12)
        else:
            leg_vel = np.zeros(12)
        
        # 6. Estimate linear velocity
        if self.use_leg_odometry and current_time is not None:
            dt = (current_time - self.prev_time) if self.prev_time is not None else 0.02
            left_angles, right_angles = self._extract_leg_angles(joint_positions)
            lin_vel = self.leg_odom.update(left_angles, right_angles, left_contact, right_contact, dt)
        else:
            # Fallback: simple IMU integration (drifts!)
            if current_time is not None and self.prev_time is not None:
                dt = current_time - self.prev_time
                # Remove gravity and integrate (very simplified)
                accel_body = gravity_raw - projected_gravity * 9.81
                self.imu_velocity += accel_body * dt
                self.imu_velocity *= 0.95  # Decay to prevent runaway
            lin_vel = self.imu_velocity
        
        # 7. Build observation vector (56 dim)
        obs = np.concatenate([
            lin_vel,                              # 3: linear velocity
            ang_vel,                              # 3: angular velocity
            projected_gravity,                    # 3: gravity projection
            commands,                             # 3: velocity commands
            leg_pos - self._get_default_leg_pos(),  # 12: leg positions relative to default
            leg_vel,                              # 12: leg velocities
            self.prev_actions,                    # 12: previous actions
            arm_pos - self._get_default_arm_pos(),  # 8: arm positions relative to default
        ])
        
        # Update state
        self.prev_joint_pos = leg_pos.copy()
        self.prev_time = current_time
        
        return obs
    
    def update_prev_actions(self, actions: np.ndarray):
        """Update previous actions buffer."""
        self.prev_actions = actions.copy()
    
    def reset(self):
        """Reset state for new episode."""
        self.prev_actions = np.zeros(12)
        self.prev_joint_pos = None
        self.prev_time = None
        self.imu_velocity = np.zeros(3)
        if self.leg_odom:
            self.leg_odom.reset()
    
    def _get_leg_positions(self, joint_positions: Dict[str, float]) -> np.ndarray:
        """Extract leg joint positions in correct order."""
        return np.array([joint_positions.get(j, 0.0) for j in self.LEG_JOINTS])
    
    def _get_arm_positions(self, joint_positions: Dict[str, float]) -> np.ndarray:
        """Extract arm joint positions in correct order."""
        return np.array([joint_positions.get(j, 0.0) for j in self.ARM_JOINTS])
    
    def _get_default_leg_pos(self) -> np.ndarray:
        """Get default leg positions."""
        return np.array([self.DEFAULT_POSITIONS[j] for j in self.LEG_JOINTS])
    
    def _get_default_arm_pos(self) -> np.ndarray:
        """Get default arm positions."""
        return np.array([self.DEFAULT_POSITIONS[j] for j in self.ARM_JOINTS])
    
    def _extract_leg_angles(self, joint_positions: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        """Extract left and right leg angles in kinematic order."""
        left_angles = np.array([
            joint_positions.get('l_hip_yaw', 0.0),
            joint_positions.get('l_hip_roll', 0.0),
            joint_positions.get('l_hip_pitch', 0.0),
            joint_positions.get('l_knee', 0.0),
            joint_positions.get('l_ank_pitch', 0.0),
            joint_positions.get('l_ank_roll', 0.0),
        ])
        right_angles = np.array([
            joint_positions.get('r_hip_yaw', 0.0),
            joint_positions.get('r_hip_roll', 0.0),
            joint_positions.get('r_hip_pitch', 0.0),
            joint_positions.get('r_knee', 0.0),
            joint_positions.get('r_ank_pitch', 0.0),
            joint_positions.get('r_ank_roll', 0.0),
        ])
        return left_angles, right_angles


if __name__ == "__main__":
    # Test observation builder
    builder = ObservationBuilder(use_leg_odometry=True)
    
    # Simulated sensor data
    imu_data = (0.0, 0.0, -9.81, 0.0, 0.0, 0.0)  # Standing still
    joint_positions = {j: 0.0 for j in builder.LEG_JOINTS + builder.ARM_JOINTS}
    commands = np.array([0.0, 0.0, 0.0])  # No command
    
    obs = builder.build(imu_data, joint_positions, commands, 
                       left_contact=True, right_contact=True, current_time=0.0)
    
    print(f"\nObservation shape: {obs.shape}")
    print(f"Observation:\n{obs}")

