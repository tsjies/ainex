#!/usr/bin/env python3
"""
Test Kinematics in Isaac Lab

This script validates that our forward kinematics implementation
matches the actual robot link positions in Isaac Lab simulation.

Usage:
    cd ainex-sim
    .venv/bin/python ainex_phase_1/milestone_3/test_kinematics_isaaclab.py --headless

Author: Ainex Project
"""

import argparse
import os
import sys

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test kinematics against Isaac Lab simulation.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Test code after app launch."""

import numpy as np
import torch

# Import environment (handles all device/setup correctly)
from ainex_phase_1.envs.ainex_env import AinexEnv
from ainex_phase_1.envs.ainex_env_cfg import AinexEnvCfg

# Import our kinematics
from kinematics import LegKinematics


def get_foot_positions_from_sim(robot, base_pos_w, base_quat_w) -> tuple:
    """Get actual foot link positions from simulation in body frame."""
    # Get link positions (world frame)
    link_state = robot.data.body_state_w
    
    # Find foot link indices
    left_foot_idx = None
    right_foot_idx = None
    
    body_names = robot.data.body_names
    for i, name in enumerate(body_names):
        if 'l_ank_roll_link' in name:
            left_foot_idx = i
        elif 'r_ank_roll_link' in name:
            right_foot_idx = i
    
    if left_foot_idx is None or right_foot_idx is None:
        print(f"[ERROR] Could not find foot links. Bodies: {body_names}")
        return None, None
    
    # Get positions (world frame)
    left_pos_w = link_state[0, left_foot_idx, :3].cpu().numpy()
    right_pos_w = link_state[0, right_foot_idx, :3].cpu().numpy()
    
    # Transform to body frame (subtract base position)
    # For now, simple approach assuming robot is mostly upright
    left_body = left_pos_w - base_pos_w
    right_body = right_pos_w - base_pos_w
    
    return left_body, right_body


def get_joint_angles_from_sim(robot) -> tuple:
    """Get joint angles from simulation in kinematic order."""
    joint_pos = robot.data.joint_pos[0].cpu().numpy()
    joint_names = robot.data.joint_names
    
    # Create name to index mapping
    name_to_idx = {name: i for i, name in enumerate(joint_names)}
    
    # Extract in kinematic order [hip_yaw, hip_roll, hip_pitch, knee, ank_pitch, ank_roll]
    left_angles = np.array([
        joint_pos[name_to_idx.get('l_hip_yaw', 0)],
        joint_pos[name_to_idx.get('l_hip_roll', 0)],
        joint_pos[name_to_idx.get('l_hip_pitch', 0)],
        joint_pos[name_to_idx.get('l_knee', 0)],
        joint_pos[name_to_idx.get('l_ank_pitch', 0)],
        joint_pos[name_to_idx.get('l_ank_roll', 0)],
    ])
    
    right_angles = np.array([
        joint_pos[name_to_idx.get('r_hip_yaw', 0)],
        joint_pos[name_to_idx.get('r_hip_roll', 0)],
        joint_pos[name_to_idx.get('r_hip_pitch', 0)],
        joint_pos[name_to_idx.get('r_knee', 0)],
        joint_pos[name_to_idx.get('r_ank_pitch', 0)],
        joint_pos[name_to_idx.get('r_ank_roll', 0)],
    ])
    
    return left_angles, right_angles


def main():
    """Test kinematics against simulation."""
    print("\n" + "="*60)
    print("  KINEMATICS VALIDATION TEST")
    print("="*60 + "\n")
    
    # Create environment (handles all simulation setup)
    env_cfg = AinexEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.use_curriculum = False
    env_cfg.domain_randomization_enabled = False  # Clean test
    
    print("[Test] Creating environment...")
    env = AinexEnv(cfg=env_cfg)
    
    # Initialize our kinematics
    kin = LegKinematics()
    
    # Reset environment
    env.reset()
    
    # Let it settle
    print("[Test] Letting robot settle...")
    zero_action = torch.zeros(1, 12, device=env.device)
    for _ in range(30):
        env.step(zero_action)
    
    # Get robot reference
    robot = env._robot
    
    print("\n" + "-"*60)
    print("Running validation tests...")
    print("-"*60)
    
    # Test 1: Current state (after settling)
    print("\n[Test 1] Default standing pose (after settling)")
    
    # Get base position
    base_pos_w = robot.data.root_pos_w[0].cpu().numpy()
    base_quat_w = robot.data.root_quat_w[0].cpu().numpy()
    
    # Get actual foot positions from simulation
    sim_left, sim_right = get_foot_positions_from_sim(robot, base_pos_w, base_quat_w)
    
    # Get joint angles
    left_angles, right_angles = get_joint_angles_from_sim(robot)
    
    print(f"  Joint angles (rad):")
    print(f"    Left:  {np.array2string(left_angles, precision=3, floatmode='fixed')}")
    print(f"    Right: {np.array2string(right_angles, precision=3, floatmode='fixed')}")
    
    # Compute positions using our kinematics
    fk_left = kin.forward_kinematics(left_angles, is_left=True)
    fk_right = kin.forward_kinematics(right_angles, is_left=False)
    
    # Compare
    print(f"\n  Left foot:")
    print(f"    Sim:  [{sim_left[0]*1000:7.2f}, {sim_left[1]*1000:7.2f}, {sim_left[2]*1000:7.2f}] mm")
    print(f"    FK:   [{fk_left[0]*1000:7.2f}, {fk_left[1]*1000:7.2f}, {fk_left[2]*1000:7.2f}] mm")
    left_error = np.linalg.norm(sim_left - fk_left) * 1000
    print(f"    Error: {left_error:.2f} mm")
    
    print(f"\n  Right foot:")
    print(f"    Sim:  [{sim_right[0]*1000:7.2f}, {sim_right[1]*1000:7.2f}, {sim_right[2]*1000:7.2f}] mm")
    print(f"    FK:   [{fk_right[0]*1000:7.2f}, {fk_right[1]*1000:7.2f}, {fk_right[2]*1000:7.2f}] mm")
    right_error = np.linalg.norm(sim_right - fk_right) * 1000
    print(f"    Error: {right_error:.2f} mm")
    
    # Test 2: Apply some actions and test again
    print("\n" + "-"*60)
    print("[Test 2] After applying random actions")
    
    # Apply random small actions
    for _ in range(20):
        action = torch.randn(1, 12, device=env.device) * 0.3
        env.step(action)
    
    # Get new state
    base_pos_w = robot.data.root_pos_w[0].cpu().numpy()
    sim_left2, sim_right2 = get_foot_positions_from_sim(robot, base_pos_w, base_quat_w)
    left_angles2, right_angles2 = get_joint_angles_from_sim(robot)
    
    fk_left2 = kin.forward_kinematics(left_angles2, is_left=True)
    fk_right2 = kin.forward_kinematics(right_angles2, is_left=False)
    
    print(f"  Joint angles (rad):")
    print(f"    Left:  {np.array2string(left_angles2, precision=3, floatmode='fixed')}")
    print(f"    Right: {np.array2string(right_angles2, precision=3, floatmode='fixed')}")
    
    print(f"\n  Left foot:")
    print(f"    Sim:  [{sim_left2[0]*1000:7.2f}, {sim_left2[1]*1000:7.2f}, {sim_left2[2]*1000:7.2f}] mm")
    print(f"    FK:   [{fk_left2[0]*1000:7.2f}, {fk_left2[1]*1000:7.2f}, {fk_left2[2]*1000:7.2f}] mm")
    left_error2 = np.linalg.norm(sim_left2 - fk_left2) * 1000
    print(f"    Error: {left_error2:.2f} mm")
    
    print(f"\n  Right foot:")
    print(f"    Sim:  [{sim_right2[0]*1000:7.2f}, {sim_right2[1]*1000:7.2f}, {sim_right2[2]*1000:7.2f}] mm")
    print(f"    FK:   [{fk_right2[0]*1000:7.2f}, {fk_right2[1]*1000:7.2f}, {fk_right2[2]*1000:7.2f}] mm")
    right_error2 = np.linalg.norm(sim_right2 - fk_right2) * 1000
    print(f"    Error: {right_error2:.2f} mm")
    
    # Test 3: Velocity estimation with leg odometry
    print("\n" + "-"*60)
    print("[Test 3] Leg odometry velocity estimation")
    
    from kinematics import LegOdometry
    leg_odom = LegOdometry()
    
    dt = env_cfg.sim.dt * env_cfg.decimation  # Actual step dt
    
    # Run for a few steps and track velocities
    vel_errors = []
    for i in range(20):
        # Get ground truth velocity from simulation
        true_vel = robot.data.root_lin_vel_b[0].cpu().numpy()
        
        # Get joint angles
        left_ang, right_ang = get_joint_angles_from_sim(robot)
        
        # Estimate velocity using leg odometry
        # Assume both feet in contact for now
        est_vel = leg_odom.update(left_ang, right_ang, 
                                  left_contact=True, right_contact=True, dt=dt)
        
        error = np.linalg.norm(true_vel[:2] - est_vel[:2])  # XY error
        vel_errors.append(error)
        
        # Step with small action
        action = torch.randn(1, 12, device=env.device) * 0.2
        env.step(action)
    
    avg_vel_error = np.mean(vel_errors[5:])  # Skip first few (warmup)
    print(f"  Average XY velocity error: {avg_vel_error*1000:.1f} mm/s")
    
    # Summary
    print("\n" + "="*60)
    print("  VALIDATION SUMMARY")
    print("="*60)
    
    max_pos_error = max(left_error, right_error, left_error2, right_error2)
    
    print(f"  Position errors:")
    print(f"    Test 1 (standing): Left={left_error:.1f}mm, Right={right_error:.1f}mm")
    print(f"    Test 2 (moving):   Left={left_error2:.1f}mm, Right={right_error2:.1f}mm")
    print(f"    Max error: {max_pos_error:.1f}mm")
    print(f"  Velocity error: {avg_vel_error*1000:.1f} mm/s")
    
    print("-"*60)
    if max_pos_error < 50:  # 50mm tolerance (we may need to calibrate)
        print("  ✓ POSITION TEST PASSED (error < 50mm)")
        print("  Note: Errors may be due to coordinate frame differences.")
        print("        Fine-tuning the kinematics may improve accuracy.")
    else:
        print(f"  ✗ POSITION TEST NEEDS CALIBRATION (max error = {max_pos_error:.1f}mm)")
    print("="*60 + "\n")
    
    # Cleanup
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
