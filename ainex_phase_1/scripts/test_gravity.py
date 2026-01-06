#!/usr/bin/env python3
"""Test if gravity is working by dropping the robot from height."""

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
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationCfg, SimulationContext

def main():
    print("\n[Gravity Test] Spawning robot at 0.5m and checking if it falls...")
    
    # Get USD path - use the new floating base USD
    usd_path = "/tmp/Ainex_floating/ainex_floating.usd"
    
    # Simulation setup
    sim_cfg = SimulationCfg(dt=1.0 / 240.0)
    sim = SimulationContext(sim_cfg)
    
    # Ground plane
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/ground", ground_cfg)
    
    # Light
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
    light_cfg.func("/World/Light", light_cfg)
    
    # Robot config - spawn HIGH (0.5m) to test gravity
    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,  # GRAVITY ENABLED
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                # fix_root_link=False causes issues with this USD - commenting out
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),  # Spawn at 0.5m height
            joint_pos={".*": 0.0},
        ),
        actuators={
            "all": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=0.0,  # No stiffness - let it fall freely
                damping=0.0,
            ),
        },
    )
    
    robot = Articulation(robot_cfg)
    sim.reset()
    robot.update(sim_cfg.dt)
    
    print(f"[Gravity Test] Initial height: {robot.data.root_pos_w[0, 2].item():.3f}m")
    print(f"[Gravity Test] Gravity enabled: {not robot_cfg.spawn.rigid_props.disable_gravity}")
    print("\n[Gravity Test] Stepping physics for 2 seconds...")
    
    heights = []
    for i in range(480):  # 2 seconds at 240Hz
        sim.step()
        robot.update(sim_cfg.dt)
        
        height = robot.data.root_pos_w[0, 2].item()
        vel_z = robot.data.root_lin_vel_w[0, 2].item()
        
        if i % 60 == 0:  # Print every 0.25s
            print(f"  t={i/240:.2f}s: height={height:.3f}m, vel_z={vel_z:.3f}m/s")
        heights.append(height)
    
    final_height = heights[-1]
    initial_height = heights[0]
    
    print(f"\n[Gravity Test] Results:")
    print(f"  Initial height: {initial_height:.3f}m")
    print(f"  Final height:   {final_height:.3f}m")
    print(f"  Height change:  {final_height - initial_height:.3f}m")
    
    if final_height < initial_height - 0.1:
        print("  ✅ GRAVITY IS WORKING - robot fell!")
    else:
        print("  ❌ GRAVITY NOT WORKING - robot did not fall!")

if __name__ == "__main__":
    main()

