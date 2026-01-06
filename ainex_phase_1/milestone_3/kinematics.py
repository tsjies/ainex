#!/usr/bin/env python3
"""
Ainex Forward/Inverse Kinematics Module

This module provides kinematics for the Ainex humanoid robot legs.
Used for:
1. Leg odometry (velocity estimation from joint angles + contact)
2. Foot position calculation
3. Workspace analysis

Robot dimensions from URDF: ainex_modified.urdf
Coordinate frame (body frame):
    X: Forward
    Y: Left  
    Z: Up

Author: Ainex Project
"""

import math
import numpy as np
from typing import Tuple, Optional


class LegKinematics:
    """
    Kinematics for Ainex humanoid robot legs based on URDF.
    
    Joint order: [hip_yaw, hip_roll, hip_pitch, knee, ank_pitch, ank_roll]
    
    URDF kinematic chain (right leg example):
        body_link → r_hip_yaw → r_hip_roll → r_hip_pitch → r_knee → r_ank_pitch → r_ank_roll
    """
    
    # Ainex robot dimensions from URDF (meters)
    # From URDF joint origins:
    HIP_OFFSET_Y = 0.029       # body → hip_yaw: xyz="0 ±0.029 0"
    HIP_OFFSET_X = -0.01955    # hip_yaw → hip_roll: xyz="-0.01955 0 -0.0255"
    HIP_OFFSET_Z1 = -0.0255    # hip_yaw → hip_roll Z offset
    HIP_OFFSET_X2 = 0.019      # hip_roll → hip_pitch: xyz="0.019 ±0.02 0"
    HIP_OFFSET_Y2 = 0.02       # hip_roll → hip_pitch Y offset
    
    THIGH_LENGTH = 0.0969      # hip_pitch → knee: xyz="~0 0 -0.0969"
    SHIN_LENGTH = 0.0891       # knee → ank_pitch: xyz="~0 0 -0.0891"
    
    ANKLE_OFFSET_X = -0.019    # ank_pitch → ank_roll: xyz="-0.019 ±0.02 0"
    ANKLE_OFFSET_Y = 0.02      # ank_pitch → ank_roll Y offset
    
    # Ground contact offset (foot sole to ankle roll joint)
    FOOT_HEIGHT = 0.018        # Approximate ground contact offset
    
    def __init__(self):
        """Initialize leg kinematics with URDF dimensions."""
        print(f"[LegKinematics] Initialized (URDF-based):")
        print(f"  Thigh: {self.THIGH_LENGTH*1000:.1f}mm, Shin: {self.SHIN_LENGTH*1000:.1f}mm")
        print(f"  Hip Y offset: ±{self.HIP_OFFSET_Y*1000:.1f}mm")

    def forward_kinematics(self, joint_angles: np.ndarray, is_left: bool = True) -> np.ndarray:
        """
        Compute foot (ankle roll link) position relative to body center.
        
        Uses full DH-style transformation chain matching URDF.
        
        Args:
            joint_angles: [hip_yaw, hip_roll, hip_pitch, knee, ank_pitch, ank_roll] in radians
            is_left: True for left leg, False for right leg
            
        Returns:
            foot_pos: [x, y, z] foot position in body frame (meters)
        """
        hip_yaw, hip_roll, hip_pitch, knee, ank_pitch, ank_roll = joint_angles
        
        # Sign adjustments based on URDF axis definitions
        # Left leg: axis signs may differ from right leg
        sign_y = 1.0 if is_left else -1.0
        
        # Start at body origin, trace through kinematic chain
        pos = np.array([0.0, 0.0, 0.0])
        
        # 1. body → hip_yaw joint: translation only
        pos[1] += sign_y * self.HIP_OFFSET_Y
        
        # Build cumulative rotation matrix
        R = np.eye(3)
        
        # 2. Apply hip_yaw rotation (around Z, axis="0 0 -1" in URDF)
        R = R @ self._rot_z(-hip_yaw)
        
        # Translation: hip_yaw → hip_roll
        offset = np.array([self.HIP_OFFSET_X, 0.0, self.HIP_OFFSET_Z1])
        pos += R @ offset
        
        # 3. Apply hip_roll rotation (around X, axis="-1 0 0" in URDF)
        R = R @ self._rot_x(-hip_roll)
        
        # Translation: hip_roll → hip_pitch
        offset = np.array([self.HIP_OFFSET_X2, sign_y * self.HIP_OFFSET_Y2, 0.0])
        pos += R @ offset
        
        # 4. Apply hip_pitch rotation (around Y, axis="0 -1 0" for right in URDF)
        if is_left:
            R = R @ self._rot_y(hip_pitch)
        else:
            R = R @ self._rot_y(-hip_pitch)
        
        # Translation: hip_pitch → knee (thigh)
        offset = np.array([0.0, 0.0, -self.THIGH_LENGTH])
        pos += R @ offset
        
        # 5. Apply knee rotation (around Y, axis="0 -1 0" for right in URDF)
        if is_left:
            R = R @ self._rot_y(knee)
        else:
            R = R @ self._rot_y(-knee)
        
        # Translation: knee → ank_pitch (shin)
        offset = np.array([0.0, 0.0, -self.SHIN_LENGTH])
        pos += R @ offset
        
        # 6. Apply ank_pitch rotation (around Y, axis="0 1 0" for right in URDF)
        if is_left:
            R = R @ self._rot_y(-ank_pitch)
        else:
            R = R @ self._rot_y(ank_pitch)
        
        # Translation: ank_pitch → ank_roll
        offset = np.array([self.ANKLE_OFFSET_X, sign_y * self.ANKLE_OFFSET_Y, 0.0])
        pos += R @ offset
        
        # 7. Apply ank_roll rotation (for orientation, but we just want position)
        # ank_roll doesn't affect position of ank_roll_link origin
        
        # Optional: add foot height offset to get ground contact point
        # offset = np.array([0.0, 0.0, -self.FOOT_HEIGHT])
        # pos += R @ offset
        
        return pos

    def forward_kinematics_simplified(self, joint_angles: np.ndarray, is_left: bool = True) -> np.ndarray:
        """
        Simplified forward kinematics for velocity estimation.
        
        Uses a planar model which is sufficient for velocity tracking
        since errors cancel out in derivatives.
        
        Args:
            joint_angles: [hip_yaw, hip_roll, hip_pitch, knee, ank_pitch, ank_roll] in radians
            is_left: True for left leg, False for right leg
            
        Returns:
            foot_pos: [x, y, z] approximate foot position in body frame (meters)
        """
        hip_yaw, hip_roll, hip_pitch, knee, ank_pitch, ank_roll = joint_angles
        
        sign_y = 1.0 if is_left else -1.0
        
        # Simplified planar model
        # Total leg reach in sagittal plane (X-Z)
        leg_angle = hip_pitch + knee  # Combined pitch
        
        # Thigh position
        thigh_x = self.THIGH_LENGTH * math.sin(hip_pitch)
        thigh_z = -self.THIGH_LENGTH * math.cos(hip_pitch)
        
        # Shin position (relative to knee)
        shin_x = self.SHIN_LENGTH * math.sin(leg_angle)
        shin_z = -self.SHIN_LENGTH * math.cos(leg_angle)
        
        # Total position
        x = thigh_x + shin_x
        z = thigh_z + shin_z - 0.05  # Offset for hip height
        
        # Y position (simplified hip roll effect)
        y = sign_y * self.HIP_OFFSET_Y + sign_y * abs(z) * math.sin(hip_roll)
        
        return np.array([x, y, z])

    def forward_kinematics_both_legs(self, left_angles: np.ndarray, 
                                      right_angles: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute both foot positions.
        
        Args:
            left_angles: Left leg joint angles [6]
            right_angles: Right leg joint angles [6]
            
        Returns:
            (left_foot_pos, right_foot_pos): Both foot positions in body frame
        """
        left_pos = self.forward_kinematics(left_angles, is_left=True)
        right_pos = self.forward_kinematics(right_angles, is_left=False)
        return left_pos, right_pos

    def get_stance_foot_velocity(self, 
                                  left_angles: np.ndarray,
                                  right_angles: np.ndarray,
                                  prev_left_angles: np.ndarray,
                                  prev_right_angles: np.ndarray,
                                  left_contact: bool,
                                  right_contact: bool,
                                  dt: float) -> np.ndarray:
        """
        Estimate body velocity using stance foot assumption.
        
        When a foot is in contact with ground, it's stationary.
        Body velocity = -d(foot_position_in_body_frame)/dt
        
        This uses the simplified model since we only need relative changes.
        
        Args:
            left_angles: Current left leg angles
            right_angles: Current right leg angles
            prev_left_angles: Previous left leg angles
            prev_right_angles: Previous right leg angles
            left_contact: True if left foot in contact
            right_contact: True if right foot in contact
            dt: Time step (seconds)
            
        Returns:
            velocity: [vx, vy, vz] body velocity estimate in body frame
        """
        if dt <= 0:
            return np.zeros(3)
        
        # Use simplified kinematics for velocity (offset errors cancel)
        # Get current foot positions
        left_pos = self.forward_kinematics_simplified(left_angles, is_left=True)
        right_pos = self.forward_kinematics_simplified(right_angles, is_left=False)
        
        # Get previous foot positions
        prev_left_pos = self.forward_kinematics_simplified(prev_left_angles, is_left=True)
        prev_right_pos = self.forward_kinematics_simplified(prev_right_angles, is_left=False)
        
        # Velocity from each leg (if foot is stance, body moves opposite to foot-in-body motion)
        left_vel = -(left_pos - prev_left_pos) / dt if left_contact else None
        right_vel = -(right_pos - prev_right_pos) / dt if right_contact else None
        
        # Combine based on contact state
        if left_contact and right_contact:
            # Both feet in contact - average
            return (left_vel + right_vel) / 2
        elif left_contact:
            return left_vel
        elif right_contact:
            return right_vel
        else:
            # Both feet in air - can't estimate from leg odometry
            return np.zeros(3)

    @staticmethod
    def _rot_x(angle: float) -> np.ndarray:
        """Rotation matrix around X axis."""
        c, s = math.cos(angle), math.sin(angle)
        return np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ])

    @staticmethod
    def _rot_y(angle: float) -> np.ndarray:
        """Rotation matrix around Y axis."""
        c, s = math.cos(angle), math.sin(angle)
        return np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])

    @staticmethod
    def _rot_z(angle: float) -> np.ndarray:
        """Rotation matrix around Z axis."""
        c, s = math.cos(angle), math.sin(angle)
        return np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])


class LegOdometry:
    """
    Leg odometry for body velocity estimation.
    
    Uses forward kinematics and contact detection to estimate
    body linear velocity without external sensors.
    """
    
    def __init__(self, filter_alpha: float = 0.3):
        """
        Initialize leg odometry.
        
        Args:
            filter_alpha: Low-pass filter coefficient (0-1, higher = less filtering)
        """
        self.kin = LegKinematics()
        self.prev_left_angles = None
        self.prev_right_angles = None
        self.velocity_filter = np.zeros(3)
        self.filter_alpha = filter_alpha
        
    def update(self, 
               left_angles: np.ndarray,
               right_angles: np.ndarray,
               left_contact: bool,
               right_contact: bool,
               dt: float) -> np.ndarray:
        """
        Update velocity estimate with new joint angles.
        
        Args:
            left_angles: Left leg joint angles [6]
            right_angles: Right leg joint angles [6]
            left_contact: True if left foot in contact
            right_contact: True if right foot in contact
            dt: Time step (seconds)
            
        Returns:
            velocity: [vx, vy, vz] filtered body velocity in body frame
        """
        if self.prev_left_angles is None:
            self.prev_left_angles = left_angles.copy()
            self.prev_right_angles = right_angles.copy()
            return np.zeros(3)
        
        # Get raw velocity estimate
        raw_vel = self.kin.get_stance_foot_velocity(
            left_angles, right_angles,
            self.prev_left_angles, self.prev_right_angles,
            left_contact, right_contact,
            dt
        )
        
        # Low-pass filter
        self.velocity_filter = (
            self.filter_alpha * raw_vel + 
            (1 - self.filter_alpha) * self.velocity_filter
        )
        
        # Update previous angles
        self.prev_left_angles = left_angles.copy()
        self.prev_right_angles = right_angles.copy()
        
        return self.velocity_filter.copy()
    
    def reset(self):
        """Reset odometry state."""
        self.prev_left_angles = None
        self.prev_right_angles = None
        self.velocity_filter = np.zeros(3)


if __name__ == "__main__":
    # Quick test
    kin = LegKinematics()
    
    # Default standing pose (all zeros)
    zero_angles = np.zeros(6)
    
    print("\n--- Full FK Test ---")
    left_foot = kin.forward_kinematics(zero_angles, is_left=True)
    right_foot = kin.forward_kinematics(zero_angles, is_left=False)
    
    print(f"Default pose (all zeros):")
    print(f"  Left foot:  x={left_foot[0]*1000:6.1f}mm, y={left_foot[1]*1000:6.1f}mm, z={left_foot[2]*1000:6.1f}mm")
    print(f"  Right foot: x={right_foot[0]*1000:6.1f}mm, y={right_foot[1]*1000:6.1f}mm, z={right_foot[2]*1000:6.1f}mm")
    
    print("\n--- Simplified FK Test (for velocity) ---")
    left_simple = kin.forward_kinematics_simplified(zero_angles, is_left=True)
    right_simple = kin.forward_kinematics_simplified(zero_angles, is_left=False)
    
    print(f"Default pose (simplified):")
    print(f"  Left foot:  x={left_simple[0]*1000:6.1f}mm, y={left_simple[1]*1000:6.1f}mm, z={left_simple[2]*1000:6.1f}mm")
    print(f"  Right foot: x={right_simple[0]*1000:6.1f}mm, y={right_simple[1]*1000:6.1f}mm, z={right_simple[2]*1000:6.1f}mm")
    
    # Test with bent knee
    bent_angles = np.array([0, 0, 0.3, 0.6, -0.3, 0])
    left_bent = kin.forward_kinematics(bent_angles, is_left=True)
    
    print(f"\nBent pose (hip_pitch=0.3, knee=0.6):")
    print(f"  Left foot:  x={left_bent[0]*1000:6.1f}mm, y={left_bent[1]*1000:6.1f}mm, z={left_bent[2]*1000:6.1f}mm")
