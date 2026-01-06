#!/usr/bin/env python3
"""
Milestone 0: Ainex sim sanity check in Isaac Lab.

What it does:
- Launches Isaac Sim (headless by default via env ISAAC_SIM_HEADLESS)
- Spawns a ground plane
- Loads Ainex from a *local* USD copy in this phase folder
- Steps physics for a short duration while applying simple joint position targets

Expected outcome:
- Robot spawns stably
- Contacts work (no falling-through, no explosion)
- Joints accept position targets (basic actuation sanity)
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

import argparse

from isaaclab.app import AppLauncher


def _resolve_ainex_usd() -> str:
    # We keep a local copy of robot files in this phase folder.
    # The "main composition file" is ainex.usd.
    # Try Docker path first, then fall back to native path
    docker_path = "/phase/robot/Ainex/ainex.usd"
    native_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "robot", "Ainex", "ainex.usd")
    
    if os.path.isfile(docker_path):
        return docker_path
    elif os.path.isfile(native_path):
        return native_path
    else:
        raise FileNotFoundError(
            f"Cannot find Ainex USD at {docker_path} (Docker) or {native_path} (native). "
            "Did you copy the robot assets into 'ainex_phase_1/robot/Ainex/'?"
        )


def main() -> None:
    # Launch Isaac Sim (required before importing most Isaac Lab modules)
    parser = argparse.ArgumentParser(description="Ainex Phase 1 Milestone 0 sanity check")
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument(
        "--stay_alive",
        action="store_true",
        help="Keep Isaac Sim running after the sanity check (useful for streaming client connection).",
    )
    args_cli = parser.parse_args()
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app  # noqa: F841

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import DCMotorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sim import SimulationCfg, SimulationContext

    print("[PHASE0] Starting Isaac Lab Milestone 0 sanity check...")
    usd_path = _resolve_ainex_usd()
    print(f"[PHASE0] Using Ainex USD: {usd_path}")

    # Simulation settings: run fast enough for stability checks.
    sim_cfg = SimulationCfg(dt=1.0 / 240.0, render_interval=4)
    sim = SimulationContext(sim_cfg)

    # Ground + light
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/ground", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    # Minimal Ainex articulation cfg: load USD and apply simple DC motor actuators for all joints.
    # We intentionally keep this script independent of any installed isaaclab_assets package.
    ainex_cfg = ArticulationCfg(
        prim_path="/World/Ainex",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # Conservative initial height; tune once we see the actual base pose in sim.
            pos=(0.0, 0.0, 0.24),
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators={
            "body": DCMotorCfg(
                joint_names_expr=[".*"],
                effort_limit=80.0,
                saturation_effort=80.0,
                velocity_limit=10.0,
                stiffness=40.0,
                damping=2.0,
                friction=0.05,
            ),
        },
    )

    robot = Articulation(ainex_cfg)
    sim.reset()

    # Print joint/body names so we can align later rewards/feet names.
    robot.update(sim_cfg.dt)
    print(f"[PHASE0] Num joints: {robot.num_joints}")
    print(f"[PHASE0] Joint names (all): {robot.joint_names}")
    print(f"[PHASE0] Body names (first 30): {robot.body_names[:30]}")
    # Print indexed joint names for clarity
    print("[PHASE0] Joint index mapping:")
    for i, name in enumerate(robot.joint_names):
        print(f"  [{i:2d}] {name}")

    # Basic control loop: hold zero for a moment, then wiggle a single joint (if it exists).
    steps = 240 * 6  # ~6 seconds
    t0 = time.time()

    # Choose a joint to test - using shoulder first (more visually obvious when arms are free)
    # Then fall back to hip/knee joints
    test_joint_name_candidates = ["l_sho_pitch", "r_sho_pitch", "l_hip_pitch", "r_hip_pitch", "l_knee", "r_knee"]
    test_joint = next((n for n in test_joint_name_candidates if n in robot.joint_names), None)
    test_joint_index = robot.joint_names.index(test_joint) if test_joint is not None else None
    if test_joint is None:
        print("[PHASE0] No expected joint name found for wiggle test. Will hold all joints at zero.")
    else:
        print(f"[PHASE0] Wiggle test joint: {test_joint} (idx={test_joint_index})")
        print(f"[PHASE0] NOTE: Testing shoulder joint first - should see arm swing clearly!")

    # Start from default positions
    target = robot.data.default_joint_pos.clone()

    for i in range(steps):
        # sine wiggle on one joint to verify actuation
        if test_joint_index is not None:
            phase = i * sim_cfg.dt
            # +/- 0.5 rad (~28 deg) at 0.5 Hz for clear visual feedback
            target[:, test_joint_index] = 0.5 * np.sin(2.0 * np.pi * 0.5 * phase)

        robot.set_joint_position_target(target)
        sim.step()
        robot.update(sim_cfg.dt)

        if i % 240 == 0:
            root_z = float(robot.data.root_pos_w[0, 2].cpu().numpy())
            root_lin = robot.data.root_lin_vel_w[0].cpu().numpy()
            print(f"[PHASE0] t={i/240.0:>4.1f}s root_z={root_z:.3f} lin_vel=({root_lin[0]:+.3f},{root_lin[1]:+.3f},{root_lin[2]:+.3f})")

    dt_wall = time.time() - t0
    print(f"[PHASE0] Completed {steps} steps in {dt_wall:.2f}s wall-time.")
    print("[PHASE0] If the robot stayed stable and joints responded, Milestone 0 is good.")

    # Keep the app alive (streaming containers don't show a local window; you connect via a client).
    if args_cli.stay_alive:
        print("[PHASE0] stay_alive enabled: keeping Isaac Sim running. Press Ctrl+C to exit.")
        try:
            while True:
                sim.step()
                robot.update(sim_cfg.dt)
                time.sleep(0.01)
        except KeyboardInterrupt:
            print("[PHASE0] Received Ctrl+C, shutting down.")


if __name__ == "__main__":
    main()


