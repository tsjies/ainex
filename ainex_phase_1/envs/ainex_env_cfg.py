# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Ainex balancing/walking environment."""

import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .ainex_cfg import AINEX_CFG


@configclass
class AinexEnvCfg(DirectRLEnvCfg):
    """Configuration for the Ainex locomotion environment.

    Observations (56 dim):
    - Base linear velocity in body frame (3)
    - Base angular velocity in body frame (3)
    - Projected gravity vector (3)
    - Velocity commands (3: vx, vy, yaw_rate)
    - Leg joint positions relative to default (12)
    - Leg joint velocities (12)
    - Previous actions (12)
    - Arm joint positions relative to default (8) - for disturbance awareness

    Actions (12 dim):
    - Leg joint position targets (delta from default)
    """

    # Environment
    episode_length_s = 20.0
    decimation = 4  # Policy runs at 50 Hz (200 Hz physics / 4)
    action_scale = 0.25  # Scale actions to joint position deltas
    action_space = 12  # Leg joints only
    observation_space = 56  # See docstring (48 + 8 arm joints)
    state_space = 0

    # Simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,  # 200 Hz physics
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    # Terrain - flat ground
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=2.0,
        replicate_physics=True,
    )

    # Robot
    robot = AINEX_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # Contact sensor for feet and body
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=True,
    )

    # Termination
    termination_height = 0.05  # Fall if base drops below this (standing is ~0.09m)
    max_tilt_angle = 0.78  # ~45 degrees - fall if robot tilts beyond this (roll or pitch)

    # Reward scales (positive = good, negative = penalty)
    # WALKING IS PRIORITY - velocity tracking must dominate
    
    # Tracking rewards - MUCH STRONGER
    lin_vel_reward_scale = 8.0  # Track commanded velocity - PRIMARY GOAL
    ang_vel_reward_scale = 2.0  # Track commanded yaw rate

    # Gait rewards (for walking) - tuned for human-like gait
    feet_air_time_reward_scale = 20.0  # Reward for proper swing phase duration (increased from 12.0)
    foot_contact_reward_scale = 8.0   # Reward for alternating foot contacts
    foot_clearance_reward_scale = 5.0  # Reward for lifting feet off ground (NEW)
    
    # Penalties - balance but don't dominate
    z_vel_penalty_scale = -2.0  # Penalize vertical bouncing
    roll_pitch_penalty_scale = -2.0  # Penalize tilting (reduced - allow some sway)
    joint_torque_penalty_scale = -0.00005  # Energy efficiency
    joint_accel_penalty_scale = -2.5e-7  # Smooth motion
    action_rate_penalty_scale = -0.01  # Smooth actions
    feet_stumble_penalty_scale = -1.0  # Penalize feet hitting ground hard
    step_frequency_penalty_scale = -3.0  # Penalize too-rapid stepping
    stork_penalty_scale = -10.0  # Penalize standing on one leg too long
    alive_reward_scale = 0.5  # Reward for not falling (reduced - don't encourage passivity)
    base_height_reward_scale = 0.5  # Reward for maintaining height (reduced)

    # Gait parameters - tuned for small humanoid robot
    target_air_time = 0.15  # Target swing phase ~150ms (optimal for small robot)
    min_air_time = 0.06     # Minimum air time to count as a step (60ms)
    max_air_time = 0.30     # Maximum air time before penalty (300ms) - prevent stork stance
    target_step_frequency = 2.5  # Target ~2.5 steps/sec per foot (brisk walking)
    target_foot_clearance = 0.02  # Target foot height during swing (2cm)
    target_base_height = 0.20  # Target standing height
    
    # Command ranges for walking - START VERY SLOW
    command_ranges = {
        "lin_vel_x": (0.0, 0.15),  # Forward velocity (m/s) - very slow to start
        "lin_vel_y": (0.0, 0.0),  # No lateral for now
        "ang_vel_z": (0.0, 0.0),  # No turning for now
    }

    # Arm disturbance settings (simulate natural arm swing while walking)
    arm_disturbance_enabled = True  # Enable random arm movements
    arm_disturbance_amplitude = 0.25  # Max amplitude in radians (~15 degrees) - realistic
    arm_disturbance_freq_range = (0.2, 0.5)  # Natural walking pace (Hz)

    # Curriculum learning
    use_curriculum = True  # Enable automatic curriculum progression
    curriculum_start_stage = 0  # Starting curriculum stage (0-6)

    # ==========================================================================
    # DOMAIN RANDOMIZATION FOR SIM-TO-REAL TRANSFER
    # ==========================================================================
    
    # Master switch for domain randomization
    domain_randomization_enabled = True
    
    # --- Friction Randomization ---
    # Ground friction varies between environments (simulates different floor types)
    friction_range = (0.5, 1.5)  # Multiplicative factor on base friction (1.0)
    
    # --- Mass Randomization ---
    # Robot link masses vary (simulates payload, manufacturing variance)
    mass_randomization_enabled = True
    mass_scale_range = (0.8, 1.2)  # ±20% mass variation
    
    # --- Motor Strength Randomization ---
    # Actuator gains vary (simulates motor wear, voltage fluctuations)
    motor_strength_randomization_enabled = True
    motor_strength_range = (0.8, 1.2)  # ±20% strength variation
    
    # --- Observation Noise ---
    # Add noise to observations (simulates sensor noise)
    observation_noise_enabled = True
    obs_noise_scales = {
        "lin_vel": 0.1,       # m/s noise on velocity estimates
        "ang_vel": 0.2,       # rad/s noise on gyroscope
        "gravity": 0.05,      # noise on IMU gravity projection
        "joint_pos": 0.01,    # rad noise on joint encoders
        "joint_vel": 0.5,     # rad/s noise on joint velocity
    }
    
    # --- External Force Perturbations ---
    # Random pushes during training (simulates gentle bumps, small disturbances)
    push_enabled = True
    push_interval_range = (8.0, 20.0)  # Seconds between pushes (less frequent)
    push_force_range = (2.0, 8.0)      # Force magnitude in N (gentler: ~light tap)
    push_duration = 0.1                 # Push duration in seconds
    
    # --- Action Delay/Latency ---
    # Simulate communication latency (1-3 control steps)
    action_delay_enabled = True
    action_delay_range = (1, 3)  # Steps of delay (at 50Hz: 20-60ms)
    
    # --- Initial State Randomization ---
    # Random starting pose variations
    init_state_randomization_enabled = True
    init_pos_noise = 0.02      # meters XY noise
    init_rot_noise = 0.1       # radians noise on yaw
    init_joint_noise = 0.05    # radians noise on joint positions
    init_vel_noise = 0.1       # m/s noise on initial velocity

