#!/usr/bin/env python3
# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play/evaluate a trained Ainex policy."""

import argparse
import os
import sys

# Unbuffered output for real-time logging
sys.stdout.reconfigure(line_buffering=True)

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Play a trained Ainex policy.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint file.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Play code after app launch."""

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# Import our environment
from envs import AinexEnv, AinexEnvCfg
from envs.agents import AinexStandPPORunnerCfg


def main():
    """Play trained Ainex policy."""
    print("[Play] Setting up Ainex environment...")

    # Create environment config
    env_cfg = AinexEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 30.0  # Longer episodes for viewing
    
    # CRITICAL: Disable curriculum to force manual commands
    # If this is True, the robot will start at Stage 0 (Stand) and ignore command_ranges below!
    env_cfg.use_curriculum = False
    
    # Use constant command for easier debugging
    env_cfg.command_ranges = {
        "lin_vel_x": (0.0, 0.0),    # Start with STATIONARY to verify stability
        "lin_vel_y": (0.0, 0.0),    # No lateral
        "ang_vel_z": (0.0, 0.0),    # No turning
    }

    # Create agent config
    agent_cfg = AinexStandPPORunnerCfg()

    # Find checkpoint
    if args_cli.checkpoint:
        checkpoint_path = args_cli.checkpoint
    else:
        # Find latest run in ainex_curriculum (updated from ainex_stand)
        log_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs", "rsl_rl", "ainex_curriculum"
        )
        if not os.path.exists(log_root):
             # Fallback to stand if curriculum not found
             print(f"[Play] Warning: {log_root} not found, falling back to ainex_stand")
             log_root = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "outputs", "rsl_rl", "ainex_stand"
            )
             
        runs = sorted([d for d in os.listdir(log_root) if os.path.isdir(os.path.join(log_root, d))])
        if not runs:
            raise FileNotFoundError(f"No runs found in {log_root}")
        latest_run = runs[-1]
        # Find best/latest checkpoint
        run_dir = os.path.join(log_root, latest_run)
        checkpoints = sorted([f for f in os.listdir(run_dir) if f.endswith('.pt')])
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoints found in {run_dir}")
        checkpoint_path = os.path.join(run_dir, checkpoints[-1])  # Latest

    print(f"[Play] Loading checkpoint: {checkpoint_path}")

    # Create environment
    env = AinexEnv(cfg=env_cfg)
    print(f"[Play] Created {args_cli.num_envs} environments")

    # Wrap for RSL-RL
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    # Create runner (using temp dir for logs)
    import tempfile
    log_dir = tempfile.mkdtemp()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device="cuda")

    # Load checkpoint
    runner.load(checkpoint_path)
    print("[Play] Loaded policy successfully!")

    # Get policy
    policy = runner.get_inference_policy(device="cuda")

    # Run evaluation loop
    print("[Play] Running policy... Press Ctrl+C to stop.")
    obs = env.get_observations()

    step = 0
    try:
        while simulation_app.is_running():
            # Get actions from policy
            with torch.no_grad():
                actions = policy(obs)

            # Step environment (RSL-RL wrapper returns: obs, rewards, dones, infos)
            obs, _, dones, _ = env.step(actions)

            step += 1
            
            # SETTLE PHASE: Steps 0-50 (1 second)
            # Let the robot drop from spawn height (0.12m) to ground (0.09m) and stabilize.
            if step < 50:
                env.unwrapped._commands[:] = 0.0  # Zero command
            
            # KICKSTART: Step 50
            # Apply push only after settling
            elif step == 50:
                print("[Play] Settle complete. Applying kickstart (0.15 m/s)...")
                root_vel = env.unwrapped._robot.data.default_root_state[:, 7:].clone()
                root_vel[:, 0] = 0.15
                env.unwrapped._robot.write_root_velocity_to_sim(root_vel, env_ids=None)
                # Apply command immediately after push
                env.unwrapped._commands[:, 0] = 0.15
            
            # WALK PHASE: Step 50+
            else:
                env.unwrapped._commands[:, 0] = 0.15
            
            if step % 50 == 0:
                # Access internal robot state for logging
                robot = env.unwrapped._robot
                pos = robot.data.root_pos_w
                lin_vel = robot.data.root_lin_vel_b
                
                base_height = pos[:, 2].mean().item()
                base_x = pos[:, 0].mean().item()
                vel_x = lin_vel[:, 0].mean().item()
                
                print(f"[Play] Step {step}: vx={vel_x:.3f} m/s, height={base_height:.3f}m, pos_x={base_x:.2f}")

    except KeyboardInterrupt:
        print("\n[Play] Stopped by user.")

    # Close
    env.close()
    print("[Play] Done!")


if __name__ == "__main__":
    main()
    simulation_app.close()
