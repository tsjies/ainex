#!/usr/bin/env python3
"""
Servo Configuration for Ainex Robot

Maps joint names to servo IDs and provides conversion between
radians and servo pulse values (0-1000).

Based on hiwonder_servo_controller.yaml configuration.

Author: Ainex Project
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class ServoConfig:
    """Configuration for a single servo."""
    servo_id: int
    joint_name: str
    init_pulse: int  # Center/neutral position in pulse units (0-1000)
    min_pulse: int
    max_pulse: int
    # Conversion factor: radians = (pulse - init_pulse) * rad_per_pulse
    # Default: 1000 pulse = 240 degrees = 4.19 radians → ~0.00419 rad/pulse
    # But servos typically have 0-1000 = 0-240° range
    rad_per_pulse: float = 0.004189  # 240° / 1000 pulses in radians
    inverted: bool = False  # If True, positive radians = decreasing pulse
    
    def pulse_to_radians(self, pulse: int) -> float:
        """Convert servo pulse to radians relative to neutral."""
        delta = pulse - self.init_pulse
        if self.inverted:
            delta = -delta
        return delta * self.rad_per_pulse
    
    def radians_to_pulse(self, radians: float) -> int:
        """Convert radians to servo pulse."""
        delta = radians / self.rad_per_pulse
        if self.inverted:
            delta = -delta
        pulse = int(self.init_pulse + delta)
        # Clamp to valid range
        return max(self.min_pulse, min(self.max_pulse, pulse))


# Servo configurations based on hiwonder_servo_controller.yaml
# Pulse range 0-1000, typical servo range is 240 degrees
# init values are the neutral standing positions

SERVO_CONFIGS: Dict[str, ServoConfig] = {
    # ===== LEFT LEG =====
    'l_ank_roll': ServoConfig(
        servo_id=1, joint_name='l_ank_roll',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'l_ank_pitch': ServoConfig(
        servo_id=3, joint_name='l_ank_pitch',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'l_knee': ServoConfig(
        servo_id=5, joint_name='l_knee',
        init_pulse=240, min_pulse=0, max_pulse=1000  # Bent at init
    ),
    'l_hip_pitch': ServoConfig(
        servo_id=7, joint_name='l_hip_pitch',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'l_hip_roll': ServoConfig(
        servo_id=9, joint_name='l_hip_roll',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'l_hip_yaw': ServoConfig(
        servo_id=11, joint_name='l_hip_yaw',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    
    # ===== RIGHT LEG =====
    'r_ank_roll': ServoConfig(
        servo_id=2, joint_name='r_ank_roll',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'r_ank_pitch': ServoConfig(
        servo_id=4, joint_name='r_ank_pitch',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'r_knee': ServoConfig(
        servo_id=6, joint_name='r_knee',
        init_pulse=760, min_pulse=0, max_pulse=1000  # Bent at init (opposite direction)
    ),
    'r_hip_pitch': ServoConfig(
        servo_id=8, joint_name='r_hip_pitch',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'r_hip_roll': ServoConfig(
        servo_id=10, joint_name='r_hip_roll',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'r_hip_yaw': ServoConfig(
        servo_id=12, joint_name='r_hip_yaw',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    
    # ===== LEFT ARM =====
    'l_sho_pitch': ServoConfig(
        servo_id=13, joint_name='l_sho_pitch',
        init_pulse=875, min_pulse=0, max_pulse=1000,
        inverted=True  # min/max swapped in config
    ),
    'l_sho_roll': ServoConfig(
        servo_id=15, joint_name='l_sho_roll',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'l_el_pitch': ServoConfig(
        servo_id=17, joint_name='l_el_pitch',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'l_el_yaw': ServoConfig(
        servo_id=19, joint_name='l_el_yaw',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    
    # ===== RIGHT ARM =====
    'r_sho_pitch': ServoConfig(
        servo_id=14, joint_name='r_sho_pitch',
        init_pulse=125, min_pulse=0, max_pulse=1000,
        inverted=True  # min/max swapped in config
    ),
    'r_sho_roll': ServoConfig(
        servo_id=16, joint_name='r_sho_roll',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'r_el_pitch': ServoConfig(
        servo_id=18, joint_name='r_el_pitch',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'r_el_yaw': ServoConfig(
        servo_id=20, joint_name='r_el_yaw',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    
    # ===== GRIPPERS =====
    'l_gripper': ServoConfig(
        servo_id=21, joint_name='l_gripper',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'r_gripper': ServoConfig(
        servo_id=22, joint_name='r_gripper',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    
    # ===== HEAD =====
    'head_pan': ServoConfig(
        servo_id=23, joint_name='head_pan',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
    'head_tilt': ServoConfig(
        servo_id=24, joint_name='head_tilt',
        init_pulse=500, min_pulse=0, max_pulse=1000
    ),
}

# Joint ordering for policy (must match training environment exactly)
LEG_JOINT_ORDER = [
    'l_hip_yaw', 'r_hip_yaw',
    'l_hip_roll', 'r_hip_roll',
    'l_hip_pitch', 'r_hip_pitch',
    'l_knee', 'r_knee',
    'l_ank_pitch', 'r_ank_pitch',
    'l_ank_roll', 'r_ank_roll'
]

ARM_JOINT_ORDER = [
    'l_sho_pitch', 'r_sho_pitch',
    'l_sho_roll', 'r_sho_roll',
    'l_el_pitch', 'r_el_pitch',
    'l_el_yaw', 'r_el_yaw'
]

# Servo IDs in leg joint order (for batch commands)
LEG_SERVO_IDS = [SERVO_CONFIGS[j].servo_id for j in LEG_JOINT_ORDER]


def get_servo_by_id(servo_id: int) -> Optional[ServoConfig]:
    """Get servo config by ID."""
    for config in SERVO_CONFIGS.values():
        if config.servo_id == servo_id:
            return config
    return None


def get_servo_by_name(joint_name: str) -> Optional[ServoConfig]:
    """Get servo config by joint name."""
    return SERVO_CONFIGS.get(joint_name)


class JointConverter:
    """
    Converts between policy actions (radians) and servo pulses.
    
    Handles the ordering and scaling expected by the trained policy.
    """
    
    def __init__(self, action_scale: float = 0.25):
        """
        Initialize converter.
        
        Args:
            action_scale: Scaling factor from policy actions to radians.
                         This should match the action_scale in training config.
        """
        self.action_scale = action_scale
        self.leg_configs = [SERVO_CONFIGS[j] for j in LEG_JOINT_ORDER]
        self.arm_configs = [SERVO_CONFIGS[j] for j in ARM_JOINT_ORDER]
    
    def actions_to_pulses(self, actions: list) -> Dict[int, int]:
        """
        Convert policy actions to servo pulse commands.
        
        Args:
            actions: 12-element list of action values from policy
            
        Returns:
            Dict mapping servo_id to pulse value
        """
        assert len(actions) == 12, f"Expected 12 actions, got {len(actions)}"
        
        pulses = {}
        for i, (action, config) in enumerate(zip(actions, self.leg_configs)):
            # Policy outputs delta from default position
            radians = action * self.action_scale
            pulse = config.radians_to_pulse(radians)
            pulses[config.servo_id] = pulse
        
        return pulses
    
    def pulses_to_positions(self, pulse_readings: Dict[int, int]) -> Dict[str, float]:
        """
        Convert servo pulse readings to joint positions in radians.
        
        Args:
            pulse_readings: Dict mapping servo_id to pulse value
            
        Returns:
            Dict mapping joint_name to position in radians
        """
        positions = {}
        for joint_name, config in SERVO_CONFIGS.items():
            if config.servo_id in pulse_readings:
                pulse = pulse_readings[config.servo_id]
                positions[joint_name] = config.pulse_to_radians(pulse)
            else:
                positions[joint_name] = 0.0  # Default if not found
        
        return positions
    
    def get_standing_pulses(self) -> Dict[int, int]:
        """Get pulse values for standing pose (all init positions)."""
        return {config.servo_id: config.init_pulse for config in self.leg_configs}


# Safety limits for walking (more restrictive than servo limits)
SAFE_JOINT_LIMITS = {
    # Joint: (min_rad, max_rad)
    'l_hip_yaw': (-0.4, 0.4),
    'r_hip_yaw': (-0.4, 0.4),
    'l_hip_roll': (-0.3, 0.5),
    'r_hip_roll': (-0.5, 0.3),
    'l_hip_pitch': (-0.8, 0.5),
    'r_hip_pitch': (-0.5, 0.8),
    'l_knee': (0.0, 1.2),  # Knee only bends one way
    'r_knee': (-1.2, 0.0),  # Opposite for right
    'l_ank_pitch': (-0.6, 0.6),
    'r_ank_pitch': (-0.6, 0.6),
    'l_ank_roll': (-0.3, 0.3),
    'r_ank_roll': (-0.3, 0.3),
}


def clamp_to_safe_limits(positions: Dict[str, float]) -> Dict[str, float]:
    """
    Clamp joint positions to safe walking limits.
    
    Args:
        positions: Dict mapping joint_name to position in radians
        
    Returns:
        Clamped positions dict
    """
    clamped = {}
    for joint_name, pos in positions.items():
        if joint_name in SAFE_JOINT_LIMITS:
            min_rad, max_rad = SAFE_JOINT_LIMITS[joint_name]
            clamped[joint_name] = max(min_rad, min(max_rad, pos))
        else:
            clamped[joint_name] = pos
    return clamped


if __name__ == "__main__":
    # Test the servo configuration
    print("="*60)
    print("  AINEX SERVO CONFIGURATION TEST")
    print("="*60)
    
    converter = JointConverter()
    
    print("\nLeg Joint Order (12 joints):")
    for i, name in enumerate(LEG_JOINT_ORDER):
        config = SERVO_CONFIGS[name]
        print(f"  [{i:2d}] {name:15s} → Servo ID {config.servo_id:2d}, init={config.init_pulse}")
    
    print("\nArm Joint Order (8 joints):")
    for i, name in enumerate(ARM_JOINT_ORDER):
        config = SERVO_CONFIGS[name]
        print(f"  [{i:2d}] {name:15s} → Servo ID {config.servo_id:2d}, init={config.init_pulse}")
    
    print("\n--- Conversion Test ---")
    # Test: small forward motion
    test_actions = [0.0] * 12  # All zeros = standing
    test_actions[4] = 0.2  # l_hip_pitch forward
    test_actions[5] = -0.1  # r_hip_pitch back
    
    pulses = converter.actions_to_pulses(test_actions)
    print(f"Actions: {test_actions}")
    print(f"Pulses: {pulses}")
    
    print("\n--- Standing Pulses ---")
    standing = converter.get_standing_pulses()
    for servo_id, pulse in standing.items():
        config = get_servo_by_id(servo_id)
        print(f"  Servo {servo_id:2d} ({config.joint_name:15s}): {pulse}")




