#!/usr/bin/env python3
"""Convert Ainex URDF to USD with floating base, handling mesh paths."""

from __future__ import annotations
import os
import sys
import re

PHASE1_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PHASE1_DIR)

def create_modified_urdf():
    """Create a URDF with absolute mesh paths (no spaces in path)."""
    urdf_path = "/media/yves-de-meersman/Data 21/Git/robotics/ainex-sim/old/ros_ws/src/ainex_simulations/ainex_description/urdf/ainex.urdf"
    # Use /tmp path to avoid spaces in path
    mesh_base = "/tmp/ainex_meshes"
    
    with open(urdf_path, 'r') as f:
        urdf_content = f.read()
    
    # Replace package:// paths with absolute paths (no spaces)
    urdf_content = urdf_content.replace(
        'package://ainex_description/meshes/',
        mesh_base + '/'
    )
    
    # Save modified URDF to /tmp as well
    output_urdf = "/tmp/ainex_floating.urdf"
    with open(output_urdf, 'w') as f:
        f.write(urdf_content)
    
    print(f"[Convert] Created modified URDF: {output_urdf}")
    return output_urdf

# Create modified URDF first
modified_urdf = create_modified_urdf()

from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

def main():
    output_dir = "/tmp/Ainex_floating"  # No spaces in path
    
    print(f"[Convert] URDF: {modified_urdf}")
    print(f"[Convert] Output: {output_dir}")
    
    # Converter config for floating base
    joint_drive_cfg = UrdfConverterCfg.JointDriveCfg(
        drive_type="force",
        target_type="position",
        gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
            stiffness=0.0,
            damping=0.0,
        ),
    )
    
    converter_cfg = UrdfConverterCfg(
        asset_path=modified_urdf,
        usd_dir=output_dir,
        usd_file_name="ainex_floating.usd",
        fix_base=False,  # KEY: Floating base!
        merge_fixed_joints=False,  # Keep joints as-is
        self_collision=False,
        joint_drive=joint_drive_cfg,
        force_usd_conversion=True,
    )
    
    print("[Convert] Converting URDF to USD with floating base...")
    converter = UrdfConverter(converter_cfg)
    
    print(f"[Convert] ✅ Done! USD saved to: {converter.usd_path}")

if __name__ == "__main__":
    main()

