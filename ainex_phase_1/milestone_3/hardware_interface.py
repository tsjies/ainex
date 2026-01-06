#!/usr/bin/env python3
"""
Hardware Interface for Ainex Robot on Raspberry Pi

Provides unified access to:
- ICM20948 IMU (accelerometer, gyroscope, magnetometer)
- Hiwonder bus servos (position read/write)

This module abstracts the hardware details and provides a clean API
for the policy deployment script.

Author: Ainex Project
"""

import time
import threading
from typing import Dict, Tuple, Optional, List
from abc import ABC, abstractmethod

import numpy as np

# Handle both package and direct imports
try:
    from .servo_config import (
        SERVO_CONFIGS, LEG_JOINT_ORDER, ARM_JOINT_ORDER,
        LEG_SERVO_IDS, JointConverter
    )
except ImportError:
    from servo_config import (
        SERVO_CONFIGS, LEG_JOINT_ORDER, ARM_JOINT_ORDER,
        LEG_SERVO_IDS, JointConverter
    )


class IMUInterface(ABC):
    """Abstract interface for IMU sensor."""
    
    @abstractmethod
    def get_data(self) -> Tuple[float, float, float, float, float, float]:
        """
        Get IMU data.
        
        Returns:
            (ax, ay, az, gx, gy, gz): Accelerometer (m/s²) and gyroscope (rad/s)
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if IMU is available."""
        pass


class ServoInterface(ABC):
    """Abstract interface for servo controller."""
    
    @abstractmethod
    def get_position(self, servo_id: int) -> Optional[int]:
        """Get servo position (0-1000)."""
        pass
    
    @abstractmethod
    def set_position(self, servo_id: int, pulse: int, duration_ms: int = 20):
        """Set servo position."""
        pass
    
    @abstractmethod
    def set_positions(self, commands: List[Tuple[int, int]], duration_ms: int = 20):
        """Set multiple servo positions at once."""
        pass
    
    @abstractmethod
    def unload(self, servo_id: int):
        """Unload (disable torque on) a servo."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if servo controller is available."""
        pass


# ============================================================================
# REAL HARDWARE IMPLEMENTATIONS
# ============================================================================

class RealIMU(IMUInterface):
    """Real ICM20948 IMU interface for Raspberry Pi."""
    
    def __init__(self):
        self._available = False
        self._imu = None
        
        try:
            from icm20948 import ICM20948
            self._imu = ICM20948()
            self._available = True
            print("[RealIMU] ICM20948 initialized successfully")
        except ImportError:
            print("[RealIMU] Warning: icm20948 module not found")
        except Exception as e:
            print(f"[RealIMU] Warning: Failed to initialize IMU: {e}")
    
    def get_data(self) -> Tuple[float, float, float, float, float, float]:
        if not self._available:
            # Return standing still data
            return (0.0, 0.0, -9.81, 0.0, 0.0, 0.0)
        
        try:
            _, accel_gyro = self._imu.read_magnetometer_data(), self._imu.read_accelerometer_gyro_data()
            ax, ay, az, gx, gy, gz = accel_gyro
            # Convert gyro from deg/s to rad/s
            gx_rad = gx * np.pi / 180.0
            gy_rad = gy * np.pi / 180.0
            gz_rad = gz * np.pi / 180.0
            return (ax, ay, az, gx_rad, gy_rad, gz_rad)
        except Exception as e:
            print(f"[RealIMU] Read error: {e}")
            return (0.0, 0.0, -9.81, 0.0, 0.0, 0.0)
    
    def is_available(self) -> bool:
        return self._available


class RealServoController(ServoInterface):
    """Real Hiwonder servo controller for Raspberry Pi."""
    
    def __init__(self, port: str = "/dev/ttyAMA0", baudrate: int = 115200):
        self._available = False
        self._controller = None
        self._lock = threading.Lock()
        
        try:
            # Try to import the Hiwonder servo controller
            import sys
            sys.path.insert(0, '/home/pi/ainex_sdk')  # Typical install location
            from ainex_sdk.hiwonder_servo_controller import HiwonderServoController
            
            self._controller = HiwonderServoController(port, baudrate)
            self._available = True
            print(f"[RealServoController] Initialized on {port}")
        except ImportError:
            print("[RealServoController] Warning: hiwonder_servo_controller not found")
            print("  Make sure ainex_sdk is installed on the robot")
        except Exception as e:
            print(f"[RealServoController] Warning: Failed to initialize: {e}")
    
    def get_position(self, servo_id: int) -> Optional[int]:
        if not self._available:
            return 500  # Return center position
        
        with self._lock:
            try:
                return self._controller.get_servo_position(servo_id)
            except Exception as e:
                print(f"[RealServoController] Read error servo {servo_id}: {e}")
                return None
    
    def set_position(self, servo_id: int, pulse: int, duration_ms: int = 20):
        if not self._available:
            return
        
        with self._lock:
            try:
                self._controller.set_servo_position(servo_id, pulse, duration_ms)
            except Exception as e:
                print(f"[RealServoController] Write error servo {servo_id}: {e}")
    
    def set_positions(self, commands: List[Tuple[int, int]], duration_ms: int = 20):
        if not self._available:
            return
        
        with self._lock:
            try:
                # Convert to format expected by controller
                args = [[cmd for cmd in commands]]
                self._controller.set_servos_position(duration_ms, args)
            except Exception as e:
                print(f"[RealServoController] Batch write error: {e}")
    
    def unload(self, servo_id: int):
        if not self._available:
            return
        
        with self._lock:
            try:
                self._controller.unload_servo(servo_id, 0)
            except Exception as e:
                print(f"[RealServoController] Unload error servo {servo_id}: {e}")
    
    def is_available(self) -> bool:
        return self._available


# ============================================================================
# SIMULATED IMPLEMENTATIONS (for testing without hardware)
# ============================================================================

class SimulatedIMU(IMUInterface):
    """Simulated IMU for testing without hardware."""
    
    def __init__(self):
        self._time_start = time.time()
        print("[SimulatedIMU] Using simulated IMU data")
    
    def get_data(self) -> Tuple[float, float, float, float, float, float]:
        # Simulate slight noise on standing-still data
        t = time.time() - self._time_start
        noise = 0.01
        ax = np.random.normal(0.0, noise)
        ay = np.random.normal(0.0, noise)
        az = np.random.normal(-9.81, noise)
        gx = np.random.normal(0.0, noise * 0.1)
        gy = np.random.normal(0.0, noise * 0.1)
        gz = np.random.normal(0.0, noise * 0.1)
        return (ax, ay, az, gx, gy, gz)
    
    def is_available(self) -> bool:
        return True


class SimulatedServoController(ServoInterface):
    """Simulated servo controller for testing without hardware."""
    
    def __init__(self):
        # Initialize with standing positions
        self._positions: Dict[int, int] = {}
        for config in SERVO_CONFIGS.values():
            self._positions[config.servo_id] = config.init_pulse
        print("[SimulatedServoController] Using simulated servos")
    
    def get_position(self, servo_id: int) -> Optional[int]:
        return self._positions.get(servo_id, 500)
    
    def set_position(self, servo_id: int, pulse: int, duration_ms: int = 20):
        self._positions[servo_id] = max(0, min(1000, pulse))
    
    def set_positions(self, commands: List[Tuple[int, int]], duration_ms: int = 20):
        for servo_id, pulse in commands:
            self._positions[servo_id] = max(0, min(1000, pulse))
    
    def unload(self, servo_id: int):
        pass  # No-op for simulation
    
    def is_available(self) -> bool:
        return True


# ============================================================================
# UNIFIED HARDWARE INTERFACE
# ============================================================================

class AinexHardware:
    """
    Unified hardware interface for the Ainex robot.
    
    Provides high-level methods for reading sensors and controlling joints,
    with automatic fallback to simulated hardware if real hardware is unavailable.
    """
    
    def __init__(self, 
                 use_real_hardware: bool = True,
                 servo_port: str = "/dev/ttyAMA0",
                 action_scale: float = 0.25):
        """
        Initialize hardware interface.
        
        Args:
            use_real_hardware: Try to use real hardware (with fallback to sim)
            servo_port: Serial port for servo controller
            action_scale: Scaling factor for policy actions
        """
        self.action_scale = action_scale
        self.converter = JointConverter(action_scale=action_scale)
        
        # Initialize hardware interfaces
        if use_real_hardware:
            self.imu = RealIMU()
            self.servos = RealServoController(servo_port)
            
            # Fall back to simulation if hardware unavailable
            if not self.imu.is_available():
                print("[AinexHardware] Falling back to simulated IMU")
                self.imu = SimulatedIMU()
            
            if not self.servos.is_available():
                print("[AinexHardware] Falling back to simulated servos")
                self.servos = SimulatedServoController()
        else:
            print("[AinexHardware] Using fully simulated hardware")
            self.imu = SimulatedIMU()
            self.servos = SimulatedServoController()
        
        # State tracking
        self._last_joint_positions: Dict[str, float] = {}
        self._last_read_time: float = 0.0
        
        print(f"[AinexHardware] Initialized:")
        print(f"  IMU: {'real' if isinstance(self.imu, RealIMU) else 'simulated'}")
        print(f"  Servos: {'real' if isinstance(self.servos, RealServoController) else 'simulated'}")
    
    def get_imu_data(self) -> Tuple[float, float, float, float, float, float]:
        """
        Get IMU data.
        
        Returns:
            (ax, ay, az, gx, gy, gz): Accelerometer (m/s²) and gyroscope (rad/s)
        """
        return self.imu.get_data()
    
    def get_joint_positions(self) -> Dict[str, float]:
        """
        Read all joint positions.
        
        Returns:
            Dict mapping joint names to positions in radians
        """
        pulse_readings = {}
        
        # Read all servos
        for joint_name in LEG_JOINT_ORDER + ARM_JOINT_ORDER:
            config = SERVO_CONFIGS[joint_name]
            pulse = self.servos.get_position(config.servo_id)
            if pulse is not None:
                pulse_readings[config.servo_id] = pulse
        
        # Convert to radians
        positions = self.converter.pulses_to_positions(pulse_readings)
        
        # Cache for velocity calculation
        self._last_joint_positions = positions.copy()
        self._last_read_time = time.time()
        
        return positions
    
    def get_leg_joint_positions_array(self) -> np.ndarray:
        """
        Get leg joint positions as ordered array.
        
        Returns:
            Array of 12 joint positions in policy order
        """
        positions = self.get_joint_positions()
        return np.array([positions.get(j, 0.0) for j in LEG_JOINT_ORDER])
    
    def get_arm_joint_positions_array(self) -> np.ndarray:
        """
        Get arm joint positions as ordered array.
        
        Returns:
            Array of 8 arm joint positions in policy order
        """
        positions = self.get_joint_positions()
        return np.array([positions.get(j, 0.0) for j in ARM_JOINT_ORDER])
    
    def set_joint_actions(self, actions: np.ndarray, duration_ms: int = 20):
        """
        Send policy actions to leg servos.
        
        Args:
            actions: 12-element array of action values from policy
            duration_ms: Time for servos to reach position
        """
        # Convert actions to pulses
        pulses = self.converter.actions_to_pulses(actions.tolist())
        
        # Build command list
        commands = [(servo_id, pulse) for servo_id, pulse in pulses.items()]
        
        # Send to servos
        self.servos.set_positions(commands, duration_ms)
    
    def set_standing_pose(self, duration_ms: int = 500):
        """Move robot to standing pose."""
        standing_pulses = self.converter.get_standing_pulses()
        commands = [(servo_id, pulse) for servo_id, pulse in standing_pulses.items()]
        self.servos.set_positions(commands, duration_ms)
    
    def unload_all_servos(self):
        """Disable torque on all servos (emergency stop / manual positioning)."""
        for config in SERVO_CONFIGS.values():
            self.servos.unload(config.servo_id)
        print("[AinexHardware] All servos unloaded")
    
    def is_ready(self) -> bool:
        """Check if hardware is ready for operation."""
        return self.imu.is_available() and self.servos.is_available()


# ============================================================================
# CONTACT DETECTION
# ============================================================================

class ContactDetector:
    """
    Foot contact detection.
    
    For robots without dedicated contact sensors, we estimate contact
    based on leg kinematics and expected ground height.
    
    Future enhancement: Add FSR (force sensing resistor) support.
    """
    
    def __init__(self, 
                 standing_height: float = 0.20,
                 contact_threshold: float = 0.02):
        """
        Initialize contact detector.
        
        Args:
            standing_height: Expected height of robot base when standing
            contact_threshold: Height below which foot is considered in contact
        """
        self.standing_height = standing_height
        self.contact_threshold = contact_threshold
        
        # For now, assume both feet in contact (simple approach)
        # This works reasonably well for slow walking
        self._assume_contact = True
    
    def detect(self, 
               imu_data: Tuple[float, ...],
               joint_positions: Dict[str, float]) -> Tuple[bool, bool]:
        """
        Detect foot contacts.
        
        Args:
            imu_data: IMU data tuple
            joint_positions: Current joint positions
            
        Returns:
            (left_contact, right_contact): Boolean contact states
        """
        if self._assume_contact:
            return True, True
        
        # Future: Use leg kinematics to estimate foot heights
        # and detect contact based on height threshold
        return True, True


if __name__ == "__main__":
    print("="*60)
    print("  AINEX HARDWARE INTERFACE TEST")
    print("="*60)
    
    # Test with simulated hardware
    hw = AinexHardware(use_real_hardware=False)
    
    print("\n--- Reading IMU ---")
    imu = hw.get_imu_data()
    print(f"  Accel: ({imu[0]:.3f}, {imu[1]:.3f}, {imu[2]:.3f}) m/s²")
    print(f"  Gyro:  ({imu[3]:.3f}, {imu[4]:.3f}, {imu[5]:.3f}) rad/s")
    
    print("\n--- Reading Joint Positions ---")
    positions = hw.get_joint_positions()
    for joint in LEG_JOINT_ORDER[:4]:
        print(f"  {joint}: {positions[joint]:.4f} rad")
    
    print("\n--- Testing Actions ---")
    actions = np.zeros(12)
    actions[0] = 0.1  # Small hip yaw
    print(f"  Actions: {actions}")
    hw.set_joint_actions(actions)
    
    print("\n--- Standing Pose ---")
    hw.set_standing_pose()
    
    print("\nHardware interface test complete!")

