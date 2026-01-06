#!/usr/bin/env python3
"""
Safety Controller for Ainex Robot

Provides safety features for real robot deployment:
- Joint position limits
- Velocity limits
- Acceleration limits
- Fall detection
- Emergency stop
- Watchdog timer

Author: Ainex Project
"""

import time
import threading
from typing import Dict, Optional, Callable
from dataclasses import dataclass

import numpy as np

# Handle both package and direct imports
try:
    from .servo_config import LEG_JOINT_ORDER, SAFE_JOINT_LIMITS
except ImportError:
    from servo_config import LEG_JOINT_ORDER, SAFE_JOINT_LIMITS


@dataclass
class SafetyLimits:
    """Safety limit configuration."""
    # Joint limits (rad)
    max_joint_velocity: float = 5.0  # rad/s
    max_joint_acceleration: float = 50.0  # rad/s²
    
    # Body orientation limits (rad)
    max_roll: float = 0.6  # ~35 degrees
    max_pitch: float = 0.6  # ~35 degrees
    
    # Body height limits (m)
    min_height: float = 0.08
    max_height: float = 0.30
    
    # Control loop watchdog (s)
    watchdog_timeout: float = 0.1  # Max time between control steps


class SafetyMonitor:
    """
    Monitors robot state for safety violations.
    
    Uses IMU data and joint positions to detect:
    - Excessive tilt (fall detection)
    - Joint limit violations
    - Velocity/acceleration violations
    - Control loop timeout
    """
    
    def __init__(self, 
                 limits: SafetyLimits = None,
                 on_violation: Callable[[str], None] = None):
        """
        Initialize safety monitor.
        
        Args:
            limits: Safety limit configuration
            on_violation: Callback when safety violation detected
        """
        self.limits = limits or SafetyLimits()
        self.on_violation = on_violation
        
        # State tracking
        self._prev_positions: Optional[Dict[str, float]] = None
        self._prev_velocities: Optional[Dict[str, float]] = None
        self._prev_time: float = 0.0
        self._last_step_time: float = time.time()
        
        # Violation state
        self._violations: list = []
        self._is_safe = True
        
        # Watchdog
        self._watchdog_thread: Optional[threading.Thread] = None
        self._watchdog_running = False
    
    def check_imu(self, ax: float, ay: float, az: float) -> bool:
        """
        Check IMU data for safety violations.
        
        Args:
            ax, ay, az: Accelerometer readings (m/s²)
            
        Returns:
            True if safe, False if violation
        """
        # Compute roll and pitch from gravity vector
        gravity_norm = np.sqrt(ax**2 + ay**2 + az**2)
        if gravity_norm < 0.1:
            self._add_violation("IMU gravity vector near zero")
            return False
        
        # Normalized gravity
        gx = ax / gravity_norm
        gy = ay / gravity_norm
        gz = az / gravity_norm
        
        # Roll: rotation around X (atan2 of y, z)
        roll = np.arctan2(gy, -gz)
        
        # Pitch: rotation around Y (atan2 of x, z)
        pitch = np.arctan2(gx, -gz)
        
        # Check limits
        if abs(roll) > self.limits.max_roll:
            self._add_violation(f"Roll limit exceeded: {np.degrees(roll):.1f}°")
            return False
        
        if abs(pitch) > self.limits.max_pitch:
            self._add_violation(f"Pitch limit exceeded: {np.degrees(pitch):.1f}°")
            return False
        
        return True
    
    def check_joints(self, 
                     positions: Dict[str, float],
                     current_time: float) -> bool:
        """
        Check joint positions for safety violations.
        
        Args:
            positions: Joint positions in radians
            current_time: Current time in seconds
            
        Returns:
            True if safe, False if violation
        """
        is_safe = True
        
        # Check position limits
        for joint_name, pos in positions.items():
            if joint_name in SAFE_JOINT_LIMITS:
                min_rad, max_rad = SAFE_JOINT_LIMITS[joint_name]
                if pos < min_rad - 0.1 or pos > max_rad + 0.1:  # 0.1 rad tolerance
                    self._add_violation(
                        f"Joint {joint_name} position limit: {np.degrees(pos):.1f}°"
                    )
                    is_safe = False
        
        # Check velocities (if we have previous positions)
        if self._prev_positions is not None and current_time > self._prev_time:
            dt = current_time - self._prev_time
            if dt > 0:
                velocities = {}
                for joint_name in positions:
                    if joint_name in self._prev_positions:
                        vel = (positions[joint_name] - self._prev_positions[joint_name]) / dt
                        velocities[joint_name] = vel
                        
                        if abs(vel) > self.limits.max_joint_velocity:
                            self._add_violation(
                                f"Joint {joint_name} velocity limit: {vel:.1f} rad/s"
                            )
                            is_safe = False
                
                # Check accelerations (if we have previous velocities)
                if self._prev_velocities is not None:
                    for joint_name in velocities:
                        if joint_name in self._prev_velocities:
                            accel = (velocities[joint_name] - self._prev_velocities[joint_name]) / dt
                            if abs(accel) > self.limits.max_joint_acceleration:
                                self._add_violation(
                                    f"Joint {joint_name} accel limit: {accel:.1f} rad/s²"
                                )
                                is_safe = False
                
                self._prev_velocities = velocities
        
        # Update state
        self._prev_positions = positions.copy()
        self._prev_time = current_time
        self._last_step_time = time.time()
        
        return is_safe
    
    def check_actions(self, actions: np.ndarray, max_action: float = 2.0) -> bool:
        """
        Check if actions are within safe bounds.
        
        Note: Actions are checked AFTER clamping in the deployment script,
        so this is a final safety check. The policy may output larger values
        that get clamped before reaching here.
        
        Args:
            actions: Policy action output (should be clamped already)
            max_action: Maximum allowed action magnitude
            
        Returns:
            True if safe, False if violation
        """
        # Check for NaN or Inf
        if not np.all(np.isfinite(actions)):
            self._add_violation("Actions contain NaN or Inf")
            return False
        
        # Check for excessive values (after clamping, should be within range)
        if np.any(np.abs(actions) > max_action):
            self._add_violation(f"Actions too large: max={np.max(np.abs(actions)):.1f}")
            return False
        
        return True
    
    def _add_violation(self, message: str):
        """Record a safety violation."""
        self._violations.append((time.time(), message))
        self._is_safe = False
        print(f"[SAFETY] Violation: {message}")
        
        if self.on_violation:
            self.on_violation(message)
    
    def is_safe(self) -> bool:
        """Check if robot is in safe state."""
        return self._is_safe
    
    def clear_violations(self):
        """Clear violation history and reset safe state."""
        self._violations.clear()
        self._is_safe = True
    
    def get_violations(self) -> list:
        """Get list of violations."""
        return self._violations.copy()
    
    # ===== Watchdog =====
    
    def start_watchdog(self):
        """Start the watchdog timer."""
        self._watchdog_running = True
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog_thread.start()
        print("[SafetyMonitor] Watchdog started")
    
    def stop_watchdog(self):
        """Stop the watchdog timer."""
        self._watchdog_running = False
        if self._watchdog_thread:
            self._watchdog_thread.join(timeout=1.0)
        print("[SafetyMonitor] Watchdog stopped")
    
    def _watchdog_loop(self):
        """Watchdog thread loop."""
        while self._watchdog_running:
            time.sleep(0.02)  # Check at 50Hz
            
            elapsed = time.time() - self._last_step_time
            if elapsed > self.limits.watchdog_timeout:
                self._add_violation(f"Control loop timeout: {elapsed*1000:.0f}ms")
    
    def pet_watchdog(self):
        """Reset watchdog timer."""
        self._last_step_time = time.time()


class EmergencyStop:
    """
    Emergency stop controller.
    
    Provides hardware-independent emergency stop functionality
    that can be triggered from multiple sources.
    """
    
    def __init__(self):
        self._triggered = False
        self._trigger_time: float = 0.0
        self._trigger_reason: str = ""
        self._callbacks: list = []
    
    def register_callback(self, callback: Callable[[], None]):
        """Register a callback to be called on emergency stop."""
        self._callbacks.append(callback)
    
    def trigger(self, reason: str = "Unknown"):
        """
        Trigger emergency stop.
        
        Args:
            reason: Reason for the stop
        """
        if not self._triggered:
            self._triggered = True
            self._trigger_time = time.time()
            self._trigger_reason = reason
            
            print("\n" + "!"*60)
            print("  EMERGENCY STOP TRIGGERED")
            print(f"  Reason: {reason}")
            print("!"*60 + "\n")
            
            # Call all registered callbacks
            for callback in self._callbacks:
                try:
                    callback()
                except Exception as e:
                    print(f"[EmergencyStop] Callback error: {e}")
    
    def is_triggered(self) -> bool:
        """Check if emergency stop is triggered."""
        return self._triggered
    
    def reset(self):
        """Reset emergency stop (use with caution!)."""
        self._triggered = False
        self._trigger_reason = ""
        print("[EmergencyStop] Reset - emergency stop cleared")
    
    @property
    def reason(self) -> str:
        """Get the trigger reason."""
        return self._trigger_reason


class SafetyController:
    """
    Combined safety controller for robot deployment.
    
    Integrates:
    - Safety monitoring
    - Emergency stop
    - Action filtering
    """
    
    def __init__(self, 
                 limits: SafetyLimits = None,
                 unload_callback: Callable[[], None] = None):
        """
        Initialize safety controller.
        
        Args:
            limits: Safety limit configuration
            unload_callback: Function to call to unload servos
        """
        self.limits = limits or SafetyLimits()
        
        # Components
        self.e_stop = EmergencyStop()
        self.monitor = SafetyMonitor(
            limits=self.limits,
            on_violation=lambda msg: self.e_stop.trigger(f"Safety violation: {msg}")
        )
        
        # Register servo unload on emergency stop
        if unload_callback:
            self.e_stop.register_callback(unload_callback)
    
    def check_and_filter(self,
                         imu_data: tuple,
                         joint_positions: Dict[str, float],
                         actions: np.ndarray,
                         current_time: float) -> np.ndarray:
        """
        Check safety and filter actions.
        
        Args:
            imu_data: (ax, ay, az, gx, gy, gz) IMU readings
            joint_positions: Current joint positions
            actions: Proposed actions from policy
            current_time: Current time
            
        Returns:
            Safe actions (or zeros if emergency stop)
        """
        if self.e_stop.is_triggered():
            return np.zeros_like(actions)
        
        # Check IMU
        ax, ay, az, _, _, _ = imu_data
        if not self.monitor.check_imu(ax, ay, az):
            return np.zeros_like(actions)
        
        # Check joints
        if not self.monitor.check_joints(joint_positions, current_time):
            return np.zeros_like(actions)
        
        # Check actions
        if not self.monitor.check_actions(actions):
            return np.zeros_like(actions)
        
        # Pet watchdog
        self.monitor.pet_watchdog()
        
        return actions
    
    def start(self):
        """Start safety monitoring."""
        self.monitor.start_watchdog()
    
    def stop(self):
        """Stop safety monitoring."""
        self.monitor.stop_watchdog()


if __name__ == "__main__":
    print("="*60)
    print("  AINEX SAFETY CONTROLLER TEST")
    print("="*60)
    
    # Create safety controller
    safety = SafetyController(
        unload_callback=lambda: print("[TEST] Would unload servos here")
    )
    
    print("\n--- Testing IMU Check ---")
    # Normal standing
    print("Standing upright:", safety.monitor.check_imu(0, 0, -9.81))
    
    # Slight tilt
    print("Slight tilt:", safety.monitor.check_imu(2, 0, -9.5))
    
    # Fallen over
    safety.monitor.clear_violations()
    print("Fallen (should fail):", safety.monitor.check_imu(9, 0, -2))
    
    print("\n--- Testing Joint Check ---")
    safety.monitor.clear_violations()
    positions = {joint: 0.0 for joint in LEG_JOINT_ORDER}
    print("Normal positions:", safety.monitor.check_joints(positions, 0.0))
    
    # Extreme position
    positions['l_knee'] = 2.0  # Way beyond limit
    print("Extreme knee (should fail):", safety.monitor.check_joints(positions, 0.02))
    
    print("\n--- Testing Action Check ---")
    safety.monitor.clear_violations()
    actions = np.zeros(12)
    print("Zero actions:", safety.monitor.check_actions(actions))
    
    actions[0] = 10.0  # Too large
    print("Large action (should fail):", safety.monitor.check_actions(actions))
    
    print("\n--- Emergency Stop Test ---")
    safety.e_stop.trigger("Manual test trigger")
    print(f"E-stop triggered: {safety.e_stop.is_triggered()}")
    print(f"Reason: {safety.e_stop.reason}")
    
    print("\nSafety controller test complete!")

