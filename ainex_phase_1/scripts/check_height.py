#!/usr/bin/env python3
"""Quick diagnostic to check robot height and feet positions."""

from __future__ import annotations
import os
import sys

PHASE1_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PHASE1_DIR)

from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from envs import AinexEnv, AinexEnvCfg

def main():
    env_cfg = AinexEnvCfg()
    env_cfg.scene.num_envs = 1
    env = AinexEnv(cfg=env_cfg)

    print("\n[Diagnostic] Initial state:")
    base_pos = env._robot.data.root_pos_w[0]
    print(f"  Base position: x={base_pos[0]:.3f}, y={base_pos[1]:.3f}, z={base_pos[2]:.3f}")

    # Get feet body positions
    feet_links = ["l_ank_roll_link", "r_ank_roll_link"]
    for name in feet_links:
        try:
            idx = env._robot.body_names.index(name)
            foot_pos = env._robot.data.body_pos_w[0, idx]
            print(f"  {name} position: z={foot_pos[2]:.4f}m")
        except ValueError:
            print(f"  {name}: not found")

    # Step physics for a bit and check again
    print("\n[Diagnostic] After 100 physics steps (letting it settle):")
    for _ in range(100):
        actions = torch.zeros(1, 12, device=env.device)
        env.step(actions)

    base_pos = env._robot.data.root_pos_w[0]
    base_vel = env._robot.data.root_lin_vel_w[0]
    print(f"  Base position: x={base_pos[0]:.3f}, y={base_pos[1]:.3f}, z={base_pos[2]:.3f}")
    print(f"  Base velocity: vx={base_vel[0]:.4f}, vy={base_vel[1]:.4f}, vz={base_vel[2]:.4f}")

    for name in feet_links:
        try:
            idx = env._robot.body_names.index(name)
            foot_pos = env._robot.data.body_pos_w[0, idx]
            print(f"  {name} z-position: {foot_pos[2]:.4f}m (should be ~0 if on ground)")
        except ValueError:
            pass

    env.close()

if __name__ == "__main__":
    main()

