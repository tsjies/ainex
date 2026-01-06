# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train Ainex to stand using RSL-RL PPO."""

import argparse
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Train Ainex to stand with RSL-RL.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments.")
parser.add_argument("--max_iterations", type=int, default=1500, help="Max training iterations.")
parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.")
parser.add_argument("--load_run", type=str, default=None, help="Run folder to load.")
parser.add_argument("--load_checkpoint", type=str, default=None, help="Checkpoint file to load.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Training code after app launch."""

import gymnasium as gym
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# Import our environment (this registers it with gym)
from envs import AinexEnv, AinexEnvCfg
from envs.agents import AinexStandPPORunnerCfg

# For torch performance
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    """Train Ainex to stand."""
    print("[Train] Setting up Ainex standing training...")

    # Create environment config
    env_cfg = AinexEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs

    # Create agent config
    agent_cfg = AinexStandPPORunnerCfg()
    agent_cfg.max_iterations = args_cli.max_iterations

    # Setup logging directory
    log_root_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs", "rsl_rl", agent_cfg.experiment_name
    )
    os.makedirs(log_root_path, exist_ok=True)
    log_dir = os.path.join(log_root_path, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    print(f"[Train] Logging to: {log_dir}")

    # Create environment
    env = AinexEnv(cfg=env_cfg)
    print(f"[Train] Created {args_cli.num_envs} parallel environments")
    print(f"[Train] Observation space: {env.observation_space}")
    print(f"[Train] Action space: {env.action_space}")

    # Wrap for RSL-RL
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)  # Clip actions to [-1, 1]

    # Create runner
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device="cuda")

    # Resume if requested
    if args_cli.resume and args_cli.load_run and args_cli.load_checkpoint:
        checkpoint_path = os.path.join(log_root_path, args_cli.load_run, args_cli.load_checkpoint)
        print(f"[Train] Loading checkpoint: {checkpoint_path}")
        runner.load(checkpoint_path)

    print(f"[Train] Starting training for {agent_cfg.max_iterations} iterations...")
    print("[Train] Use tensorboard to monitor: tensorboard --logdir outputs/rsl_rl")

    # Train
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    print("[Train] Training complete!")

    # Close
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
