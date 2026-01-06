#!/usr/bin/env python3
# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Play Ainex with keyboard control (AZERTY layout).

Controls:
    Z / S       :  Forward / Backward
    Q / D       :  Strafe Left / Right  
    A / E       :  Turn Left / Right
    Arrow Keys  :  Alternative movement controls
    L           :  Reset commands to zero
    R           :  Reset robot position
    ESC         :  Exit
"""

import argparse
import os
import sys

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play Ainex with keyboard control.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint.")
parser.add_argument("--max_vel_x", type=float, default=0.3, help="Max forward velocity (m/s).")
parser.add_argument("--max_vel_y", type=float, default=0.15, help="Max lateral velocity (m/s).")
parser.add_argument("--max_yaw", type=float, default=0.5, help="Max yaw rate (rad/s).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Keyboard play code after app launch."""

import numpy as np
import torch
import weakref

import carb
import omni

from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from envs import AinexEnv, AinexEnvCfg
from envs.agents import AinexStandPPORunnerCfg


class AzertyKeyboard:
    """AZERTY keyboard controller for locomotion commands."""
    
    def __init__(self, v_x_sensitivity: float, v_y_sensitivity: float, omega_z_sensitivity: float):
        """Initialize keyboard controller.
        
        Args:
            v_x_sensitivity: Forward/backward velocity scaling.
            v_y_sensitivity: Lateral velocity scaling.
            omega_z_sensitivity: Yaw rate scaling.
        """
        self.v_x_sensitivity = v_x_sensitivity
        self.v_y_sensitivity = v_y_sensitivity
        self.omega_z_sensitivity = omega_z_sensitivity
        
        # Acquire omniverse interfaces
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        
        # Subscribe to keyboard events (use weakref to allow cleanup)
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )
        
        # Create key bindings
        self._create_key_bindings()
        
        # Command buffer [vx, vy, yaw]
        self._base_command = np.zeros(3)
        
        # Flags
        self._reset_robot = False
        self._quit = False
        
        print(f"[Keyboard] Initialized: {self._input.get_keyboard_name(self._keyboard)}")
    
    def __del__(self):
        """Cleanup keyboard subscription."""
        self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)
    
    def _create_key_bindings(self):
        """Create AZERTY key bindings."""
        self._INPUT_KEY_MAPPING = {
            # Forward/backward (AZERTY Z/S + arrows)
            "Z": np.asarray([1.0, 0.0, 0.0]) * self.v_x_sensitivity,
            "UP": np.asarray([1.0, 0.0, 0.0]) * self.v_x_sensitivity,
            "S": np.asarray([-1.0, 0.0, 0.0]) * self.v_x_sensitivity * 0.5,  # Slower backward
            "DOWN": np.asarray([-1.0, 0.0, 0.0]) * self.v_x_sensitivity * 0.5,
            
            # Strafe left/right (AZERTY Q/D + arrows)
            "Q": np.asarray([0.0, 1.0, 0.0]) * self.v_y_sensitivity,
            "LEFT": np.asarray([0.0, 1.0, 0.0]) * self.v_y_sensitivity,
            "D": np.asarray([0.0, -1.0, 0.0]) * self.v_y_sensitivity,
            "RIGHT": np.asarray([0.0, -1.0, 0.0]) * self.v_y_sensitivity,
            
            # Turn left/right (AZERTY A/E)
            "A": np.asarray([0.0, 0.0, 1.0]) * self.omega_z_sensitivity,
            "E": np.asarray([0.0, 0.0, -1.0]) * self.omega_z_sensitivity,
        }
    
    def _on_keyboard_event(self, event, *args, **kwargs):
        """Handle keyboard events."""
        # Key press
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "L":
                # Reset commands
                self._base_command.fill(0.0)
                print("[Keyboard] Commands reset")
            elif event.input.name == "R":
                # Reset robot
                self._reset_robot = True
            elif event.input.name == "ESCAPE":
                # Quit
                self._quit = True
            elif event.input.name in self._INPUT_KEY_MAPPING:
                self._base_command += self._INPUT_KEY_MAPPING[event.input.name]
        
        # Key release
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            if event.input.name in self._INPUT_KEY_MAPPING:
                self._base_command -= self._INPUT_KEY_MAPPING[event.input.name]
        
        return True
    
    def get_command(self) -> tuple[np.ndarray, bool, bool]:
        """Get current command state.
        
        Returns:
            Tuple of (command [vx, vy, yaw], reset_robot, quit)
        """
        reset = self._reset_robot
        self._reset_robot = False  # Clear flag after reading
        return self._base_command.copy(), reset, self._quit
    
    def close(self):
        """Cleanup."""
        self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)


def main():
    """Play Ainex with keyboard control."""
    print("[Play] Setting up Ainex environment...")

    # Environment config
    env_cfg = AinexEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 1000.0  # Very long episodes
    env_cfg.use_curriculum = False
    env_cfg.command_ranges = {
        "lin_vel_x": (-args_cli.max_vel_x, args_cli.max_vel_x),
        "lin_vel_y": (-args_cli.max_vel_y, args_cli.max_vel_y),
        "ang_vel_z": (-args_cli.max_yaw, args_cli.max_yaw),
    }

    # Agent config
    agent_cfg = AinexStandPPORunnerCfg()

    # Find checkpoint
    if args_cli.checkpoint:
        checkpoint_path = args_cli.checkpoint
    else:
        log_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs", "rsl_rl", "ainex_curriculum"
        )
        if not os.path.exists(log_root):
            log_root = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "outputs", "rsl_rl", "ainex_stand"
            )
        runs = sorted([d for d in os.listdir(log_root) if os.path.isdir(os.path.join(log_root, d))])
        if not runs:
            raise FileNotFoundError(f"No runs found in {log_root}")
        run_dir = os.path.join(log_root, runs[-1])
        checkpoints = sorted([f for f in os.listdir(run_dir) if f.endswith('.pt')])
        checkpoint_path = os.path.join(run_dir, checkpoints[-1])

    print(f"[Play] Loading checkpoint: {checkpoint_path}")

    # Create environment
    env = AinexEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    # Create runner and load policy
    import tempfile
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=tempfile.mkdtemp(), device="cuda")
    runner.load(checkpoint_path)
    policy = runner.get_inference_policy(device="cuda")
    print("[Play] Loaded policy successfully!")

    # Setup keyboard AFTER simulation is ready
    keyboard = AzertyKeyboard(
        v_x_sensitivity=args_cli.max_vel_x,
        v_y_sensitivity=args_cli.max_vel_y,
        omega_z_sensitivity=args_cli.max_yaw,
    )

    # Print controls
    print("\n" + "="*60)
    print("KEYBOARD CONTROLS (AZERTY):")
    print("  Z / S          :  Forward / Backward")
    print("  Q / D          :  Strafe Left / Right")
    print("  A / E          :  Turn Left / Right")
    print("  Arrow Keys     :  Alternative movement")
    print("  L              :  Reset commands to zero")
    print("  R              :  Reset robot position")
    print("  ESC            :  Exit")
    print("="*60)
    print("\nClick on the simulation window to give it keyboard focus!\n")

    # Run loop
    obs = env.get_observations()
    step = 0
    last_cmd = np.zeros(3)
    
    try:
        while simulation_app.is_running():
            # Read keyboard
            cmd, reset_robot, quit_app = keyboard.get_command()
            
            # Exit on ESC
            if quit_app:
                print("[Play] ESC pressed, exiting...")
                break
            
            # Reset on R
            if reset_robot:
                env.reset()
                obs = env.get_observations()
                print("[Play] Robot reset!")
                step = 0
                continue

            # Set commands to environment
            env.unwrapped._commands[:, 0] = cmd[0]
            env.unwrapped._commands[:, 1] = cmd[1]
            env.unwrapped._commands[:, 2] = cmd[2]

            # Policy inference
            with torch.no_grad():
                actions = policy(obs)

            # Step
            obs, _, dones, _ = env.step(actions)
            step += 1

            # Log on command change or every 2 seconds
            cmd_changed = not np.allclose(cmd, last_cmd, atol=0.01)
            
            if cmd_changed:
                print(f"[Cmd] vx={cmd[0]:+.2f}  vy={cmd[1]:+.2f}  yaw={cmd[2]:+.2f}")
                last_cmd = cmd.copy()
            
            # Periodic status (every 5 seconds)
            if step % 250 == 0:
                robot = env.unwrapped._robot
                vel = robot.data.root_lin_vel_b
                actual_vx = vel[:, 0].mean().item()
                actual_vy = vel[:, 1].mean().item()
                height = robot.data.root_pos_w[:, 2].mean().item()
                print(f"[Status] actual_vel=({actual_vx:.2f}, {actual_vy:.2f}) height={height:.3f}m")

    except KeyboardInterrupt:
        print("\n[Play] Stopped by user.")

    keyboard.close()
    env.close()
    print("[Play] Done!")


if __name__ == "__main__":
    main()
    simulation_app.close()
