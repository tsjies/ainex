#!/usr/bin/env python3
# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Train Ainex walking with curriculum learning.

Curriculum automatically progresses through stages:
    0: Stand still - master balance
    1: Very slow forward (0-0.05 m/s)
    2: Slow forward (0-0.10 m/s)
    3: Slow walk (0-0.15 m/s)
    4: Walk (0-0.25 m/s)
    5: Fast walk (0-0.35 m/s)
    6: Lateral movement
    7: Full motion with turning

Usage:
    # Run unattended (headless, 2-3 hours):
    python train_curriculum.py --num_envs 2048 --max_iterations 5000 --headless
    
    # Record videos during training:
    python train_curriculum.py --num_envs 2048 --max_iterations 5000 --headless --video --video_interval 1000
    
    # Quick test (30 min):
    python train_curriculum.py --num_envs 1024 --max_iterations 1500 --headless
    
    # Monitor progress:
    tensorboard --logdir outputs/rsl_rl/ainex_curriculum
"""

import argparse
import os
import sys

# Unbuffered output
sys.stdout.reconfigure(line_buffering=True)

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Train Ainex walking with curriculum.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments (4096 optimal for RTX 4090).")
parser.add_argument("--max_iterations", type=int, default=5000, help="Max training iterations.")
parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.")
parser.add_argument("--load_run", type=str, default=None, help="Run folder to load.")
parser.add_argument("--load_checkpoint", type=str, default=None, help="Checkpoint file to load.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--start_stage", type=int, default=None, help="Start curriculum at this stage (0-6).")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Enable cameras if video recording is requested
if args_cli.video:
    args_cli.enable_cameras = True

# Launch app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Training code after app launch."""

import torch
import gymnasium as gym
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# Import our environment
from envs import AinexEnv, AinexEnvCfg
from envs.agents import AinexStandPPORunnerCfg

# Torch performance
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    """Train Ainex walking with automatic curriculum."""
    print("=" * 70)
    print("  AINEX WALKING TRAINING WITH CURRICULUM LEARNING")
    print("=" * 70)
    print(f"  Environments: {args_cli.num_envs}")
    print(f"  Max iterations: {args_cli.max_iterations}")
    print("  Curriculum: ENABLED (auto-progresses through 8 stages)")
    if args_cli.video:
        print(f"  Video Recording: ENABLED (every {args_cli.video_interval} steps)")
    print("=" * 70)
    print()

    # Create environment config with curriculum
    env_cfg = AinexEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.use_curriculum = True
    
    # Set starting stage if specified
    if args_cli.start_stage is not None:
        env_cfg.curriculum_start_stage = args_cli.start_stage
        print(f"[Train] Starting curriculum at stage {args_cli.start_stage}")
    
    # Force render mode for video recording
    render_mode = "rgb_array" if args_cli.video else None

    # Agent config for curriculum training
    agent_cfg = AinexStandPPORunnerCfg()
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.save_interval = 200  # Save every 200 iterations
    agent_cfg.experiment_name = "ainex_curriculum"

    # Setup logging
    log_root_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs", "rsl_rl", agent_cfg.experiment_name
    )
    os.makedirs(log_root_path, exist_ok=True)
    
    # Use existing run folder if resuming, otherwise create new
    if args_cli.resume and args_cli.load_run:
        log_dir = os.path.join(log_root_path, args_cli.load_run)
        print(f"[Train] Resuming in existing log directory: {log_dir}")
    else:
        log_dir = os.path.join(log_root_path, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    
    print(f"[Train] Logging to: {log_dir}")
    print(f"[Train] Monitor: tensorboard --logdir {log_root_path}")
    print()

    # Create environment
    env = AinexEnv(cfg=env_cfg, render_mode=render_mode)
    print(f"[Train] Created {args_cli.num_envs} parallel environments")
    
    # Wrap for video recording (Standard Gym Wrapper)
    # This must wrap the gym-compatible env BEFORE RSL-RL wrapper
    if args_cli.video:
        # When resuming, create a subfolder with timestamp to avoid overwriting
        if args_cli.resume and args_cli.load_run:
            resume_timestamp = datetime.now().strftime("%H-%M-%S")
            video_folder = os.path.join(log_dir, "videos", f"resume_{resume_timestamp}")
        else:
            video_folder = os.path.join(log_dir, "videos")
        
        print(f"[Train] Recording videos to: {video_folder}")
        os.makedirs(video_folder, exist_ok=True)
        
        # Step trigger logic:
        # Note: RSL-RL steps the env in batches. 'step' here refers to environment steps (rollout steps).
        # We want to record every X interactions.
        video_kwargs = {
            "video_folder": video_folder,
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # Wrap for RSL-RL
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    # Create runner
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device="cuda")

    # Resume if requested
    if args_cli.resume and args_cli.load_run:
        run_path = os.path.join(log_root_path, args_cli.load_run)
        
        if args_cli.load_checkpoint:
            checkpoint_path = os.path.join(run_path, args_cli.load_checkpoint)
        else:
            # Auto-find latest checkpoint
            import glob
            checkpoints = glob.glob(os.path.join(run_path, "model_*.pt"))
            if checkpoints:
                checkpoint_path = max(checkpoints, key=os.path.getmtime)
                print(f"[Train] Auto-detected latest checkpoint: {os.path.basename(checkpoint_path)}")
            else:
                print(f"[Train] WARNING: No checkpoints found in {run_path}")
                checkpoint_path = None
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"[Train] Loading checkpoint: {checkpoint_path}")
            runner.load(checkpoint_path)
        elif checkpoint_path:
            print(f"[Train] WARNING: Checkpoint not found: {checkpoint_path}")

    print()
    print("[Train] " + "=" * 50)
    print("[Train] Training started! This can run unattended.")
    print("[Train] Curriculum will auto-progress based on performance.")
    print("[Train] Press Ctrl+C to stop early (model will be saved).")
    print("[Train] " + "=" * 50)
    print()

    # Train - curriculum updates happen automatically in the environment
    try:
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    except KeyboardInterrupt:
        print("\n[Train] Interrupted! Saving final model...")
        runner.save(os.path.join(log_dir, "model_interrupted.pt"))

    print()
    print("[Train] " + "=" * 50)
    print("[Train] Training complete!")
    print(f"[Train] Models saved in: {log_dir}")
    if args_cli.video:
        print(f"[Train] Videos saved in: {os.path.join(log_dir, 'videos')}")
    print("[Train] " + "=" * 50)

    # Close
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
