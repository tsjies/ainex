#!/usr/bin/env python3
"""Convert Ainex URDF to USD with floating base (gravity enabled)."""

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

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

def main():
    # Paths
    urdf_path = "/media/yves-de-meersman/Data 21/Git/robotics/ainex-sim/old/ros_ws/src/ainex_simulations/ainex_description/urdf/ainex.urdf"
    output_dir = os.path.join(PHASE1_DIR, "robot", "Ainex_floating")
    
    print(f"[Convert] URDF: {urdf_path}")
    print(f"[Convert] Output: {output_dir}")
    
    # Converter config for floating base
    # Set joint_drive gains
    joint_drive_cfg = UrdfConverterCfg.JointDriveCfg(
        drive_type="force",
        target_type="position",
        gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
            stiffness=0.0,  # Will be set later in articulation config
            damping=0.0,
        ),
    )
    
    converter_cfg = UrdfConverterCfg(
        asset_path=urdf_path,
        usd_dir=output_dir,
        usd_file_name="ainex_floating.usd",
        fix_base=False,  # KEY: This makes it floating base (gravity works!)
        merge_fixed_joints=True,  # Merge base_link with body_link
        self_collision=False,
        joint_drive=joint_drive_cfg,
        force_usd_conversion=True,  # Force regeneration
    )
    
    print("[Convert] Converting URDF to USD with floating base...")
    converter = UrdfConverter(converter_cfg)
    
    print(f"[Convert] ✅ Done! USD saved to: {converter.usd_path}")
    print("[Convert] Update ainex_cfg.py to use this new USD file.")

if __name__ == "__main__":
    main()

