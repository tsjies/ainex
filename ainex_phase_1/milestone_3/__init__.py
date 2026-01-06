"""
Milestone 3: Sim-to-Real Deployment for Ainex Robot

This package provides tools for deploying trained walking policies
on the real Ainex robot running on a Raspberry Pi.

Modules:
- export_policy: Export trained PyTorch models to ONNX
- deploy_policy: Main deployment script
- hardware_interface: Unified interface to IMU and servos
- servo_config: Servo ID mapping and conversion
- safety_controller: Safety limits and emergency stop
- observation_builder: Build observations from sensor data
- kinematics: Forward kinematics for leg odometry
"""

from .kinematics import LegKinematics, LegOdometry
from .observation_builder import ObservationBuilder
from .servo_config import (
    ServoConfig, SERVO_CONFIGS, LEG_JOINT_ORDER, ARM_JOINT_ORDER,
    JointConverter, SAFE_JOINT_LIMITS
)

__all__ = [
    'LegKinematics',
    'LegOdometry', 
    'ObservationBuilder',
    'ServoConfig',
    'SERVO_CONFIGS',
    'LEG_JOINT_ORDER',
    'ARM_JOINT_ORDER',
    'JointConverter',
    'SAFE_JOINT_LIMITS',
]
