#!/usr/bin/env python3
"""
Policy Deployment Script for Real Ainex Robot

This script runs the trained walking policy on the real Ainex robot.
It should be run on the Raspberry Pi connected to the robot.

Features:
- ONNX Runtime inference for efficient CPU inference
- Real-time IMU and servo reading
- Leg odometry for velocity estimation
- Safety limits and emergency stop
- Smooth startup/shutdown sequences

Usage:
    python deploy_policy.py --policy policy.onnx --duration 30

Author: Ainex Project
"""

import argparse
import signal
import sys
import time
from typing import Optional

import numpy as np

# Local imports - handle both package and direct imports
try:
    from .hardware_interface import AinexHardware, ContactDetector
    from .observation_builder import ObservationBuilder
    from .servo_config import LEG_JOINT_ORDER, ARM_JOINT_ORDER, SAFE_JOINT_LIMITS
    from .safety_controller import SafetyController, SafetyLimits
except ImportError:
    from hardware_interface import AinexHardware, ContactDetector
    from observation_builder import ObservationBuilder
    from servo_config import LEG_JOINT_ORDER, ARM_JOINT_ORDER, SAFE_JOINT_LIMITS
    from safety_controller import SafetyController, SafetyLimits


class PolicyRunner:
    """
    Runs the trained walking policy on the robot.
    
    Handles the complete control loop:
    1. Read sensors (IMU, servos)
    2. Build observation vector
    3. Run policy inference
    4. Apply actions to servos
    """
    
    def __init__(self,
                 policy_path: str,
                 control_freq: float = 50.0,
                 action_scale: float = 0.25,
                 use_real_hardware: bool = True,
                 verbose: bool = False,
                 safety_enabled: bool = True):
        """
        Initialize policy runner.
        
        Args:
            policy_path: Path to ONNX or TorchScript policy file
            control_freq: Control loop frequency in Hz
            action_scale: Action scaling (should match training)
            use_real_hardware: Use real hardware (vs simulation)
            verbose: Print debug info
        """
        self.control_freq = control_freq
        self.dt = 1.0 / control_freq
        self.action_scale = action_scale
        self.verbose = verbose
        self.safety_enabled = safety_enabled
        
        # Load policy
        self.policy = self._load_policy(policy_path)
        self.policy_type = 'onnx' if policy_path.endswith('.onnx') else 'torchscript'
        
        # Initialize hardware
        self.hardware = AinexHardware(
            use_real_hardware=use_real_hardware,
            action_scale=action_scale
        )
        
        # Initialize observation builder
        self.obs_builder = ObservationBuilder(use_leg_odometry=True)
        
        # Contact detector
        self.contact_detector = ContactDetector()
        
        # Safety controller
        self.safety = SafetyController(
            limits=SafetyLimits(),
            unload_callback=self.hardware.unload_all_servos
        )
        
        # Velocity commands
        self.commands = np.zeros(3)  # [vx, vy, yaw_rate]
        
        # State
        self.running = False
        self.emergency_stop = False
        
        # Statistics
        self.step_count = 0
        self.total_inference_time = 0.0
        self.loop_overruns = 0
        
        print(f"[PolicyRunner] Initialized at {control_freq}Hz")
        print(f"  Policy: {policy_path}")
        print(f"  Action scale: {action_scale}")
    
    def _load_policy(self, policy_path: str):
        """Load policy from file (ONNX or TorchScript)."""
        print(f"[PolicyRunner] Loading policy: {policy_path}")
        
        if policy_path.endswith('.onnx'):
            try:
                import onnxruntime as ort
                
                # Use CPU provider for Raspberry Pi
                providers = ['CPUExecutionProvider']
                session = ort.InferenceSession(policy_path, providers=providers)
                
                # Get input/output names
                input_name = session.get_inputs()[0].name
                output_name = session.get_outputs()[0].name
                
                print(f"  ONNX loaded: input={input_name}, output={output_name}")
                return session
            except ImportError:
                print("ERROR: onnxruntime not installed!")
                print("  Install with: pip install onnxruntime")
                sys.exit(1)
        
        elif policy_path.endswith('.pt'):
            try:
                import torch
                model = torch.jit.load(policy_path)
                model.eval()
                print("  TorchScript model loaded")
                return model
            except ImportError:
                print("ERROR: torch not installed!")
                sys.exit(1)
        
        else:
            print(f"ERROR: Unknown policy format: {policy_path}")
            sys.exit(1)
    
    def _run_inference(self, observation: np.ndarray) -> np.ndarray:
        """Run policy inference."""
        start = time.time()
        
        if self.policy_type == 'onnx':
            import onnxruntime as ort
            input_name = self.policy.get_inputs()[0].name
            obs_input = observation.astype(np.float32).reshape(1, -1)
            outputs = self.policy.run(None, {input_name: obs_input})
            actions = outputs[0][0]
        else:
            # TorchScript
            import torch
            with torch.no_grad():
                obs_tensor = torch.from_numpy(observation).float().unsqueeze(0)
                actions = self.policy(obs_tensor).numpy()[0]
        
        self.total_inference_time += time.time() - start
        return actions
    
    def _apply_safety_limits(self, actions: np.ndarray) -> np.ndarray:
        """Apply safety limits to actions."""
        # Actions are deltas from default position
        # Convert to absolute position for limit checking
        limited_actions = actions.copy()
        
        for i, joint_name in enumerate(LEG_JOINT_ORDER):
            if joint_name in SAFE_JOINT_LIMITS:
                min_rad, max_rad = SAFE_JOINT_LIMITS[joint_name]
                # Action is scaled delta
                position = actions[i] * self.action_scale
                # Clamp and convert back to action
                position = np.clip(position, min_rad, max_rad)
                limited_actions[i] = position / self.action_scale
        
        return limited_actions
    
    def set_commands(self, vx: float = 0.0, vy: float = 0.0, yaw: float = 0.0):
        """Set velocity commands."""
        self.commands = np.array([vx, vy, yaw])
        if self.verbose:
            print(f"[PolicyRunner] Commands: vx={vx:.2f}, vy={vy:.2f}, yaw={yaw:.2f}")
    
    def step(self, current_time: float) -> np.ndarray:
        """
        Execute one control step.
        
        Args:
            current_time: Current time in seconds
            
        Returns:
            actions: Applied actions
        """
        if self.emergency_stop:
            return np.zeros(12)
        
        # 1. Read sensors
        imu_data = self.hardware.get_imu_data()
        joint_positions = self.hardware.get_joint_positions()
        
        # 2. Detect foot contacts
        left_contact, right_contact = self.contact_detector.detect(
            imu_data, joint_positions
        )
        
        # 3. Build observation
        observation = self.obs_builder.build(
            imu_data=imu_data,
            joint_positions=joint_positions,
            commands=self.commands,
            left_contact=left_contact,
            right_contact=right_contact,
            current_time=current_time
        )
        
        # 4. Run policy inference
        actions = self._run_inference(observation)
        
        # 4.5. Clamp raw actions to reasonable range
        # Policy may output large values if observations don't match training distribution
        actions = np.clip(actions, -1.0, 1.0)
        
        # 5. Apply safety checks and limits
        if self.safety_enabled:
            safe_actions = self.safety.check_and_filter(
                imu_data, joint_positions, actions, current_time
            )
            # Check if safety triggered e-stop
            if self.safety.e_stop.is_triggered():
                self.emergency_stop = True
                self.running = False
                return np.zeros(12)
        else:
            safe_actions = actions
        
        safe_actions = self._apply_safety_limits(safe_actions)
        
        # 6. Send to servos
        duration_ms = int(self.dt * 1000 * 0.8)  # Slightly faster than control period
        self.hardware.set_joint_actions(safe_actions, duration_ms)
        
        # 7. Update state
        self.obs_builder.update_prev_actions(safe_actions)
        self.step_count += 1
        
        if self.verbose and self.step_count % 50 == 0:
            print(f"[Step {self.step_count}] Actions: {safe_actions[:4]}...")
        
        return safe_actions
    
    def startup_sequence(self, duration: float = 2.0):
        """
        Smooth startup sequence.
        
        Gradually moves robot from current position to standing pose.
        """
        print("[PolicyRunner] Starting up...")
        
        # Move to standing pose slowly
        self.hardware.set_standing_pose(duration_ms=int(duration * 1000))
        time.sleep(duration)
        
        # Reset observation builder
        self.obs_builder.reset()
        
        print("[PolicyRunner] Startup complete, robot in standing pose")
    
    def shutdown_sequence(self, duration: float = 2.0):
        """
        Smooth shutdown sequence.
        
        Returns robot to standing pose.
        """
        print("[PolicyRunner] Shutting down...")
        
        # Move to standing pose
        self.hardware.set_standing_pose(duration_ms=int(duration * 1000))
        time.sleep(duration)
        
        print("[PolicyRunner] Shutdown complete")
    
    def run(self, duration: float = 10.0):
        """
        Run the control loop.
        
        Args:
            duration: How long to run (seconds)
        """
        print(f"\n[PolicyRunner] Running for {duration}s...")
        print("  Press Ctrl+C to stop\n")
        
        self.running = True
        self.emergency_stop = False
        if self.safety_enabled:
            self.safety.start()  # Start safety monitoring
        start_time = time.time()
        
        try:
            while self.running and (time.time() - start_time) < duration:
                loop_start = time.time()
                current_time = loop_start - start_time
                
                # Execute control step
                self.step(current_time)
                
                # Sleep to maintain control frequency
                elapsed = time.time() - loop_start
                sleep_time = self.dt - elapsed
                
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    self.loop_overruns += 1
                    if self.verbose:
                        print(f"  [!] Loop overrun: {elapsed*1000:.1f}ms > {self.dt*1000:.1f}ms")
        
        except KeyboardInterrupt:
            print("\n[PolicyRunner] Interrupted by user")
        
        finally:
            self.running = False
            if self.safety_enabled:
                self.safety.stop()  # Stop safety monitoring
        
        # Print statistics
        actual_duration = time.time() - start_time
        actual_freq = self.step_count / actual_duration if actual_duration > 0 else 0
        avg_inference = (self.total_inference_time / self.step_count * 1000 
                        if self.step_count > 0 else 0)
        
        print(f"\n[PolicyRunner] Statistics:")
        print(f"  Steps: {self.step_count}")
        print(f"  Duration: {actual_duration:.1f}s")
        print(f"  Actual frequency: {actual_freq:.1f}Hz")
        print(f"  Avg inference time: {avg_inference:.2f}ms")
        print(f"  Loop overruns: {self.loop_overruns}")
    
    def trigger_emergency_stop(self):
        """Trigger emergency stop - unload all servos."""
        print("\n[!!!] EMERGENCY STOP TRIGGERED")
        self.emergency_stop = True
        self.running = False
        self.hardware.unload_all_servos()


def signal_handler(sig, frame, runner: PolicyRunner):
    """Handle interrupt signals."""
    runner.trigger_emergency_stop()
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(
        description='Run trained walking policy on Ainex robot',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic run for 30 seconds
  python deploy_policy.py --policy policy.onnx --duration 30

  # Walk forward at 0.1 m/s
  python deploy_policy.py --policy policy.onnx --vx 0.1 --duration 20

  # Test with simulated hardware
  python deploy_policy.py --policy policy.onnx --simulate
"""
    )
    
    parser.add_argument('--policy', type=str, required=True,
                        help='Path to policy file (.onnx or .pt)')
    parser.add_argument('--duration', type=float, default=10.0,
                        help='Duration to run (seconds)')
    parser.add_argument('--freq', type=float, default=50.0,
                        help='Control frequency (Hz)')
    parser.add_argument('--vx', type=float, default=0.0,
                        help='Forward velocity command (m/s)')
    parser.add_argument('--vy', type=float, default=0.0,
                        help='Lateral velocity command (m/s)')
    parser.add_argument('--yaw', type=float, default=0.0,
                        help='Yaw rate command (rad/s)')
    parser.add_argument('--action-scale', type=float, default=0.25,
                        help='Action scaling factor')
    parser.add_argument('--simulate', action='store_true',
                        help='Use simulated hardware')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output')
    parser.add_argument('--no-startup', action='store_true',
                        help='Skip startup sequence')
    parser.add_argument('--no-shutdown', action='store_true',
                        help='Skip shutdown sequence')
    parser.add_argument('--no-safety', action='store_true',
                        help='Disable safety monitoring (for simulation only!)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("  AINEX WALKING POLICY DEPLOYMENT")
    print("="*60)
    
    # Warn if disabling safety on real hardware
    if args.no_safety and not args.simulate:
        print("\n[WARNING] Safety monitoring disabled on real hardware!")
        print("          This is DANGEROUS and should only be used for debugging.\n")
    
    # Create runner
    runner = PolicyRunner(
        policy_path=args.policy,
        control_freq=args.freq,
        action_scale=args.action_scale,
        use_real_hardware=not args.simulate,
        verbose=args.verbose,
        safety_enabled=not args.no_safety
    )
    
    # Setup signal handler for clean shutdown
    signal.signal(signal.SIGINT, lambda s, f: signal_handler(s, f, runner))
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler(s, f, runner))
    
    # Set velocity commands
    runner.set_commands(vx=args.vx, vy=args.vy, yaw=args.yaw)
    
    try:
        # Startup sequence
        if not args.no_startup:
            runner.startup_sequence()
        
        # Run main loop
        runner.run(duration=args.duration)
        
        # Shutdown sequence
        if not args.no_shutdown:
            runner.shutdown_sequence()
    
    except Exception as e:
        print(f"\n[ERROR] {e}")
        runner.trigger_emergency_stop()
        raise
    
    print("\nDeployment complete!")


if __name__ == "__main__":
    main()

