# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Ainex locomotion environment for RL training.

This environment trains the Ainex humanoid to balance and walk using only leg joints.
Arms make random slow movements to simulate manipulation disturbances.
"""

from __future__ import annotations

import math

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor

from .ainex_env_cfg import AinexEnvCfg
from .curriculum import WalkingCurriculum


class AinexEnv(DirectRLEnv):
    """Ainex humanoid locomotion environment with domain randomization."""

    cfg: AinexEnvCfg

    def __init__(self, cfg: AinexEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Action buffers
        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        
        # Curriculum learning (optional)
        self._use_curriculum = getattr(self.cfg, 'use_curriculum', False)
        if self._use_curriculum:
            self._curriculum = WalkingCurriculum(
                num_envs=self.num_envs,
                device=self.device,
            )
            # Set starting stage if configured
            start_stage = getattr(self.cfg, 'curriculum_start_stage', 0)
            if start_stage > 0:
                self._curriculum.set_stage(start_stage)
            print("[AinexEnv] Curriculum learning ENABLED")
        else:
            self._curriculum = None

        # Velocity commands [vx, vy, yaw_rate]
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)

        # Get leg joint indices (the ones we control)
        self._leg_joint_ids, self._leg_joint_names = self._robot.find_joints(
            ["[lr]_hip_.*", "[lr]_knee", "[lr]_ank_.*"]
        )
        print(f"[AinexEnv] Leg joints ({len(self._leg_joint_ids)}): {self._leg_joint_names}")

        # Get arm joint indices (for random disturbance movements)
        # Matches: l/r_sho_pitch, l/r_sho_roll, l/r_el_pitch, l/r_el_yaw (8 joints, excluding grippers)
        self._arm_joint_ids, self._arm_joint_names = self._robot.find_joints(
            ["[lr]_sho_.*", "[lr]_el_.*"]
        )
        print(f"[AinexEnv] Arm joints ({len(self._arm_joint_ids)}): {self._arm_joint_names}")
        
        # =======================================================================
        # DOMAIN RANDOMIZATION INITIALIZATION
        # =======================================================================
        self._domain_rand_enabled = getattr(self.cfg, 'domain_randomization_enabled', False)
        
        if self._domain_rand_enabled:
            print("[AinexEnv] Domain Randomization ENABLED")
            self._init_domain_randomization()
        else:
            print("[AinexEnv] Domain Randomization DISABLED")

        # Arm disturbance parameters
        self._arm_enabled = getattr(self.cfg, 'arm_disturbance_enabled', True)
        self._arm_amplitude = getattr(self.cfg, 'arm_disturbance_amplitude', 0.5)  # radians
        self._arm_frequency_range = getattr(self.cfg, 'arm_disturbance_freq_range', (0.2, 0.8))  # Hz
        
        # Arm movement state: phase and frequency per joint per env
        num_arm_joints = len(self._arm_joint_ids)
        self._arm_phases = torch.zeros(self.num_envs, num_arm_joints, device=self.device)
        self._arm_frequencies = torch.zeros(self.num_envs, num_arm_joints, device=self.device)
        self._arm_amplitudes = torch.zeros(self.num_envs, num_arm_joints, device=self.device)
        self._init_arm_disturbance(torch.arange(self.num_envs, device=self.device))

        # Get body indices for contact detection
        self._base_id, _ = self._contact_sensor.find_bodies("base_link")
        self._feet_ids, _ = self._contact_sensor.find_bodies(["l_ank_roll_link", "r_ank_roll_link"])
        print(f"[AinexEnv] Base body id: {self._base_id}")
        print(f"[AinexEnv] Feet body ids: {self._feet_ids}")

        # Gait tracking buffers
        self._feet_air_time = torch.zeros(self.num_envs, 2, device=self.device)  # [left, right]
        self._feet_ground_time = torch.zeros(self.num_envs, 2, device=self.device)  # time on ground
        self._last_feet_contact = torch.ones(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self._step_count = torch.zeros(self.num_envs, 2, device=self.device)  # steps per foot
        self._step_timer = torch.zeros(self.num_envs, device=self.device)  # for step frequency

        # Logging buffers
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "lin_vel_tracking",
                "ang_vel_tracking",
                "z_vel_penalty",
                "orientation_penalty",
                "torque_penalty",
                "action_rate_penalty",
                "alive_reward",
                "feet_air_time_reward",
                "foot_contact_reward",
                "foot_clearance_reward",
                "step_frequency_penalty",
                "stork_penalty",
                "base_height_reward",
            ]
        }

    def _init_arm_disturbance(self, env_ids: torch.Tensor):
        """Initialize random arm disturbance parameters for given environments."""
        num_envs = len(env_ids)
        num_arm_joints = len(self._arm_joint_ids)
        
        # Random initial phases [0, 2*pi]
        self._arm_phases[env_ids] = torch.rand(num_envs, num_arm_joints, device=self.device) * 2 * math.pi
        
        # Random frequencies within range
        freq_min, freq_max = self._arm_frequency_range
        self._arm_frequencies[env_ids] = (
            torch.rand(num_envs, num_arm_joints, device=self.device) * (freq_max - freq_min) + freq_min
        )
        
        # Random amplitudes (varying per joint for natural look)
        self._arm_amplitudes[env_ids] = (
            torch.rand(num_envs, num_arm_joints, device=self.device) * self._arm_amplitude
        )

    def _init_domain_randomization(self):
        """Initialize all domain randomization buffers."""
        # --- Motor Strength Randomization ---
        self._motor_strength = torch.ones(self.num_envs, self.cfg.action_space, device=self.device)
        
        # --- Action Delay Buffer ---
        if getattr(self.cfg, 'action_delay_enabled', False):
            max_delay = getattr(self.cfg, 'action_delay_range', (1, 3))[1]
            self._action_history = torch.zeros(
                self.num_envs, max_delay + 1, self.cfg.action_space, device=self.device
            )
            self._action_delay = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        
        # --- Push Perturbation Tracking ---
        if getattr(self.cfg, 'push_enabled', False):
            self._next_push_time = torch.zeros(self.num_envs, device=self.device)
            self._push_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._push_force = torch.zeros(self.num_envs, 3, device=self.device)
            self._push_end_time = torch.zeros(self.num_envs, device=self.device)
        
        # --- Friction Scale Per Environment ---
        self._friction_scale = torch.ones(self.num_envs, device=self.device)
        
        # Print summary
        features = []
        if getattr(self.cfg, 'friction_range', None):
            features.append(f"Friction: {self.cfg.friction_range}")
        if getattr(self.cfg, 'mass_randomization_enabled', False):
            features.append(f"Mass: {getattr(self.cfg, 'mass_scale_range', (0.8, 1.2))}")
        if getattr(self.cfg, 'motor_strength_randomization_enabled', False):
            features.append(f"Motor: {getattr(self.cfg, 'motor_strength_range', (0.8, 1.2))}")
        if getattr(self.cfg, 'observation_noise_enabled', False):
            features.append("Obs Noise: ON")
        if getattr(self.cfg, 'push_enabled', False):
            features.append(f"Push: {getattr(self.cfg, 'push_force_range', (5, 20))}N")
        if getattr(self.cfg, 'action_delay_enabled', False):
            features.append(f"Delay: {getattr(self.cfg, 'action_delay_range', (1, 3))} steps")
        if getattr(self.cfg, 'init_state_randomization_enabled', False):
            features.append("Init State: ON")
        
        print(f"[DomainRand] Features: {', '.join(features)}")

    def _randomize_domain_on_reset(self, env_ids: torch.Tensor):
        """Apply domain randomization for reset environments."""
        if not self._domain_rand_enabled:
            return
            
        num_reset = len(env_ids)
        
        # --- Motor Strength Randomization ---
        if getattr(self.cfg, 'motor_strength_randomization_enabled', False):
            strength_range = getattr(self.cfg, 'motor_strength_range', (0.8, 1.2))
            self._motor_strength[env_ids] = (
                torch.rand(num_reset, self.cfg.action_space, device=self.device)
                * (strength_range[1] - strength_range[0]) + strength_range[0]
            )
        
        # --- Action Delay Randomization ---
        if getattr(self.cfg, 'action_delay_enabled', False):
            delay_range = getattr(self.cfg, 'action_delay_range', (1, 3))
            self._action_delay[env_ids] = torch.randint(
                delay_range[0], delay_range[1] + 1, (num_reset,), device=self.device
            )
            # Clear action history for reset envs
            if hasattr(self, '_action_history'):
                self._action_history[env_ids] = 0.0
        
        # --- Push Timing Randomization ---
        if getattr(self.cfg, 'push_enabled', False):
            push_interval = getattr(self.cfg, 'push_interval_range', (5.0, 15.0))
            # Schedule first push
            self._next_push_time[env_ids] = (
                torch.rand(num_reset, device=self.device)
                * (push_interval[1] - push_interval[0]) + push_interval[0]
            )
            self._push_active[env_ids] = False
        
        # --- Friction Randomization ---
        friction_range = getattr(self.cfg, 'friction_range', None)
        if friction_range:
            self._friction_scale[env_ids] = (
                torch.rand(num_reset, device=self.device)
                * (friction_range[1] - friction_range[0]) + friction_range[0]
            )

    def _apply_observation_noise(self, obs: torch.Tensor) -> torch.Tensor:
        """Add noise to observations for sim-to-real robustness."""
        if not getattr(self.cfg, 'observation_noise_enabled', False):
            return obs
        
        noise_scales = getattr(self.cfg, 'obs_noise_scales', {})
        noisy_obs = obs.clone()
        
        # Observation layout: [lin_vel(3), ang_vel(3), gravity(3), cmd(3), 
        #                      joint_pos(12), joint_vel(12), actions(12), arm_pos(8)]
        idx = 0
        
        # Linear velocity noise (3)
        if 'lin_vel' in noise_scales:
            noisy_obs[:, idx:idx+3] += torch.randn(self.num_envs, 3, device=self.device) * noise_scales['lin_vel']
        idx += 3
        
        # Angular velocity noise (3)
        if 'ang_vel' in noise_scales:
            noisy_obs[:, idx:idx+3] += torch.randn(self.num_envs, 3, device=self.device) * noise_scales['ang_vel']
        idx += 3
        
        # Gravity projection noise (3)
        if 'gravity' in noise_scales:
            noisy_obs[:, idx:idx+3] += torch.randn(self.num_envs, 3, device=self.device) * noise_scales['gravity']
        idx += 3
        
        # Commands - no noise (these are known)
        idx += 3
        
        # Joint position noise (12)
        if 'joint_pos' in noise_scales:
            noisy_obs[:, idx:idx+12] += torch.randn(self.num_envs, 12, device=self.device) * noise_scales['joint_pos']
        idx += 12
        
        # Joint velocity noise (12)
        if 'joint_vel' in noise_scales:
            noisy_obs[:, idx:idx+12] += torch.randn(self.num_envs, 12, device=self.device) * noise_scales['joint_vel']
        idx += 12
        
        # Previous actions - no noise (these are known)
        idx += 12
        
        # Arm positions noise (8)
        if 'joint_pos' in noise_scales:
            noisy_obs[:, idx:idx+8] += torch.randn(self.num_envs, 8, device=self.device) * noise_scales['joint_pos']
        
        return noisy_obs

    def _apply_push_perturbations(self):
        """Apply random push forces during simulation."""
        if not getattr(self.cfg, 'push_enabled', False):
            return
        
        current_time = self.episode_length_buf.float() * self.step_dt
        
        # Check which environments need a new push
        needs_push = (current_time >= self._next_push_time) & ~self._push_active
        
        if needs_push.any():
            push_ids = needs_push.nonzero(as_tuple=False).squeeze(-1)
            if push_ids.dim() == 0:
                push_ids = push_ids.unsqueeze(0)
            num_push = len(push_ids)
            
            # Generate random push direction (XY plane)
            angle = torch.rand(num_push, device=self.device) * 2 * math.pi
            force_range = getattr(self.cfg, 'push_force_range', (5.0, 20.0))
            magnitude = (
                torch.rand(num_push, device=self.device) 
                * (force_range[1] - force_range[0]) + force_range[0]
            )
            
            self._push_force[push_ids, 0] = magnitude * torch.cos(angle)
            self._push_force[push_ids, 1] = magnitude * torch.sin(angle)
            self._push_force[push_ids, 2] = 0.0
            
            # Set push timing
            push_duration = getattr(self.cfg, 'push_duration', 0.1)
            self._push_active[push_ids] = True
            self._push_end_time[push_ids] = current_time[push_ids] + push_duration
            
            # Schedule next push
            push_interval = getattr(self.cfg, 'push_interval_range', (5.0, 15.0))
            self._next_push_time[push_ids] = (
                current_time[push_ids] + push_duration +
                torch.rand(num_push, device=self.device) 
                * (push_interval[1] - push_interval[0]) + push_interval[0]
            )
        
        # Apply forces to all environments (zero for non-active)
        # Isaac Lab expects forces for ALL environments when using set_external_force_and_torque
        num_bodies = self._robot.num_bodies
        forces = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)
        torques = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)
        
        # Set force on base link for active pushes
        if hasattr(self, '_base_id') and len(self._base_id) > 0:
            base_body_idx = self._base_id[0]
            forces[self._push_active, base_body_idx, :] = self._push_force[self._push_active]
        
        # Apply to all environments
        self._robot.set_external_force_and_torque(forces, torques)
        
        # Deactivate expired pushes
        push_expired = self._push_active & (current_time >= self._push_end_time)
        self._push_active[push_expired] = False

    def _get_delayed_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Apply action delay for sim-to-real latency simulation."""
        if not getattr(self.cfg, 'action_delay_enabled', False):
            return actions
        
        # Shift history buffer
        self._action_history = torch.roll(self._action_history, 1, dims=1)
        self._action_history[:, 0, :] = actions
        
        # Get delayed action for each environment
        delayed_actions = torch.zeros_like(actions)
        for i in range(self.num_envs):
            delay = self._action_delay[i].item()
            delayed_actions[i] = self._action_history[i, delay, :]
        
        return delayed_actions

    def _setup_scene(self):
        """Set up the simulation scene."""
        # Add robot
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        # Add contact sensor
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor

        # Add terrain
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        # Clone environments
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        # Add lighting
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        """Process actions before physics step."""
        self._actions = actions.clone()
        
        # Apply action delay if enabled (sim-to-real latency)
        if self._domain_rand_enabled:
            delayed_actions = self._get_delayed_actions(self._actions)
        else:
            delayed_actions = self._actions
        
        # Apply motor strength randomization
        if self._domain_rand_enabled and getattr(self.cfg, 'motor_strength_randomization_enabled', False):
            scaled_actions = delayed_actions * self._motor_strength
        else:
            scaled_actions = delayed_actions
        
        # Convert action deltas to absolute joint positions
        self._processed_actions = (
            self.cfg.action_scale * scaled_actions
            + self._robot.data.default_joint_pos[:, self._leg_joint_ids]
        )
        
        # Apply push perturbations
        if self._domain_rand_enabled:
            self._apply_push_perturbations()

    def _apply_action(self):
        """Apply actions to the robot."""
        # Apply leg actions (from policy)
        self._robot.set_joint_position_target(
            self._processed_actions, joint_ids=self._leg_joint_ids
        )
        
        # Apply arm disturbance movements (not from policy)
        if self._arm_enabled and len(self._arm_joint_ids) > 0:
            # Update arm phases based on time
            self._arm_phases += 2 * math.pi * self._arm_frequencies * self.step_dt
            
            # Compute sinusoidal arm positions
            arm_positions = (
                self._arm_amplitudes * torch.sin(self._arm_phases)
                + self._robot.data.default_joint_pos[:, self._arm_joint_ids]
            )
            
            self._robot.set_joint_position_target(
                arm_positions, joint_ids=self._arm_joint_ids
            )

    def _get_observations(self) -> dict:
        """Compute observations."""
        self._previous_actions = self._actions.clone()

        # Get leg joint states
        leg_joint_pos = self._robot.data.joint_pos[:, self._leg_joint_ids]
        leg_joint_vel = self._robot.data.joint_vel[:, self._leg_joint_ids]
        default_leg_pos = self._robot.data.default_joint_pos[:, self._leg_joint_ids]

        # Get arm joint states (policy needs to see disturbances to compensate)
        arm_joint_pos = self._robot.data.joint_pos[:, self._arm_joint_ids]
        default_arm_pos = self._robot.data.default_joint_pos[:, self._arm_joint_ids]

        obs = torch.cat(
            [
                self._robot.data.root_lin_vel_b,  # (3) base linear velocity in body frame
                self._robot.data.root_ang_vel_b,  # (3) base angular velocity in body frame
                self._robot.data.projected_gravity_b,  # (3) gravity projection
                self._commands,  # (3) velocity commands
                leg_joint_pos - default_leg_pos,  # (12) leg joint position error
                leg_joint_vel,  # (12) leg joint velocities
                self._actions,  # (12) previous actions
                arm_joint_pos - default_arm_pos,  # (8) arm joint positions (disturbance info)
            ],
            dim=-1,
        )
        
        # Apply observation noise for sim-to-real robustness
        if self._domain_rand_enabled:
            obs = self._apply_observation_noise(obs)

        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards."""
        # --- Tracking rewards ---
        # Linear velocity tracking (xy plane)
        lin_vel_error = torch.sum(
            torch.square(self._commands[:, :2] - self._robot.data.root_lin_vel_b[:, :2]),
            dim=1,
        )
        lin_vel_reward = torch.exp(-lin_vel_error / 0.1)  # Steeper - less forgiving

        # Angular velocity tracking (yaw)
        ang_vel_error = torch.square(
            self._commands[:, 2] - self._robot.data.root_ang_vel_b[:, 2]
        )
        ang_vel_reward = torch.exp(-ang_vel_error / 0.25)

        # --- Gait rewards for human-like walking ---
        # Get foot contact states from contact sensor
        feet_contact_forces = self._contact_sensor.data.net_forces_w[:, self._feet_ids, 2]  # Z forces
        feet_contact = feet_contact_forces > 1.0  # Contact if force > 1N
        
        # First contact after air time - reward good landings
        first_contact = feet_contact & ~self._last_feet_contact
        # First lift after ground time
        first_lift = ~feet_contact & self._last_feet_contact
        
        # Track step count for frequency calculation
        self._step_count += first_contact.float()
        self._step_timer += self.step_dt
        
        # Only give gait rewards when commanded to move
        is_moving = torch.abs(self._commands[:, 0]) > 0.05  # Forward velocity command > 0.05 m/s
        
        # === AIR TIME REWARD (encourage proper swing phase duration) ===
        # IMPORTANT: Capture air time BEFORE resetting for feet that just landed
        target_air_time = getattr(self.cfg, 'target_air_time', 0.15)
        min_air_time = getattr(self.cfg, 'min_air_time', 0.06)
        max_air_time = getattr(self.cfg, 'max_air_time', 0.30)
        
        # Capture air time at landing (before reset)
        air_time_at_landing = self._feet_air_time.clone()
        
        # Update air time tracking (increment for feet in air, reset for feet on ground)
        self._feet_air_time += self.step_dt  # Increment air time
        self._feet_air_time *= ~feet_contact  # Reset to 0 when in contact
        self._feet_ground_time += self.step_dt  # Increment ground time
        self._feet_ground_time *= feet_contact  # Reset to 0 when in air
        
        # Reward on landing if air time was good (between min and max)
        # Gaussian reward centered on target_air_time
        air_time_quality = torch.exp(-torch.square(air_time_at_landing - target_air_time) / 0.01)
        # Only count landings with proper air time (not too short, not too long)
        valid_landing = first_contact & (air_time_at_landing > min_air_time) & (air_time_at_landing < max_air_time)
        feet_air_time_reward = torch.sum(
            valid_landing.float() * air_time_quality, dim=1
        ) * is_moving.float()
        
        # Penalty for holding foot in air too long ("stork stance")
        stork_penalty = torch.sum(
            torch.clamp(self._feet_air_time - max_air_time, min=0) * (~feet_contact).float(), dim=1
        ) * is_moving.float()
        
        # === FOOT CONTACT ALTERNATION REWARD ===
        # Reward when exactly one foot is in contact (good for walking)
        one_foot_contact = (feet_contact[:, 0] ^ feet_contact[:, 1]).float()
        foot_contact_reward = one_foot_contact * is_moving.float()
        
        # === FOOT CLEARANCE REWARD (encourage lifting feet higher) ===
        # Get foot heights from ankle positions
        # Note: feet_ids correspond to ankle roll links
        feet_pos = self._robot.data.body_pos_w[:, self._feet_ids, :]  # [num_envs, 2, 3]
        feet_heights = feet_pos[:, :, 2]  # Z position of feet
        ground_height = self._robot.data.root_pos_w[:, 2] - getattr(self.cfg, 'target_base_height', 0.20)
        feet_clearance = feet_heights - ground_height.unsqueeze(-1)
        
        # Reward feet in air that have good clearance
        target_clearance = getattr(self.cfg, 'target_foot_clearance', 0.02)
        clearance_reward = torch.clamp(feet_clearance / target_clearance, 0, 1)  # Normalized 0-1
        # Only reward feet that are actually in the air
        foot_clearance_reward = torch.sum(
            clearance_reward * (~feet_contact).float(), dim=1
        ) * is_moving.float()
        
        # === STEP FREQUENCY PENALTY (discourage penguin shuffle) ===
        # Calculate current step frequency (steps per second per foot)
        # Reset timer periodically to get rolling average
        step_freq_window = 2.0  # seconds
        current_step_freq = self._step_count.sum(dim=1) / (self._step_timer + 0.01)  # per foot average
        target_freq = getattr(self.cfg, 'target_step_frequency', 1.5)
        
        # Penalize stepping faster than target (penguin shuffle)
        freq_excess = torch.clamp(current_step_freq - target_freq, min=0)
        step_frequency_penalty = freq_excess * is_moving.float()
        
        # Reset step counting periodically
        reset_timer = self._step_timer > step_freq_window
        self._step_count[reset_timer] = 0
        self._step_timer[reset_timer] = 0
        
        # Store last contact state
        self._last_feet_contact = feet_contact.clone()

        # --- Penalties ---
        # Vertical velocity (discourage bouncing)
        z_vel_penalty = torch.square(self._robot.data.root_lin_vel_b[:, 2])

        # Orientation penalty (stay upright)
        # projected_gravity_b should be [0, 0, -1] when upright
        orientation_penalty = torch.sum(
            torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1
        )

        # Joint torque penalty (energy efficiency)
        torque_penalty = torch.sum(torch.square(self._robot.data.applied_torque), dim=1)

        # Action rate penalty (smooth actions)
        action_rate_penalty = torch.sum(
            torch.square(self._actions - self._previous_actions), dim=1
        )

        # Alive reward
        alive_reward = torch.ones(self.num_envs, device=self.device)

        # Base height reward - encourage maintaining proper standing height
        target_height = getattr(self.cfg, 'target_base_height', 0.20)
        base_height = self._robot.data.root_pos_w[:, 2]
        height_error = torch.abs(base_height - target_height)
        base_height_reward = torch.exp(-height_error / 0.05)  # Exponential reward

        # Combine rewards
        rewards = {
            "lin_vel_tracking": lin_vel_reward * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel_tracking": ang_vel_reward * self.cfg.ang_vel_reward_scale * self.step_dt,
            "feet_air_time_reward": feet_air_time_reward * self.cfg.feet_air_time_reward_scale * self.step_dt,
            "foot_contact_reward": foot_contact_reward * self.cfg.foot_contact_reward_scale * self.step_dt,
            "foot_clearance_reward": foot_clearance_reward * getattr(self.cfg, 'foot_clearance_reward_scale', 5.0) * self.step_dt,
            "step_frequency_penalty": step_frequency_penalty * getattr(self.cfg, 'step_frequency_penalty_scale', -3.0) * self.step_dt,
            "stork_penalty": stork_penalty * getattr(self.cfg, 'stork_penalty_scale', -10.0) * self.step_dt,
            "base_height_reward": base_height_reward * getattr(self.cfg, 'base_height_reward_scale', 1.0) * self.step_dt,
            "z_vel_penalty": z_vel_penalty * self.cfg.z_vel_penalty_scale * self.step_dt,
            "orientation_penalty": orientation_penalty * self.cfg.roll_pitch_penalty_scale * self.step_dt,
            "torque_penalty": torque_penalty * self.cfg.joint_torque_penalty_scale * self.step_dt,
            "action_rate_penalty": action_rate_penalty * self.cfg.action_rate_penalty_scale * self.step_dt,
            "alive_reward": alive_reward * self.cfg.alive_reward_scale * self.step_dt,
        }

        total_reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # Log rewards
        for key, value in rewards.items():
            self._episode_sums[key] += value

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute termination conditions."""
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # Fall detection: base height below threshold
        base_height = self._robot.data.root_pos_w[:, 2]
        fallen_height = base_height < self.cfg.termination_height
        
        # Orientation-based fall detection: excessive tilt means fallen
        # Get roll and pitch from quaternion
        quat = self._robot.data.root_quat_w  # [num_envs, 4] as (w, x, y, z)
        # Extract roll and pitch using quaternion math
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        
        # Roll (rotation around x-axis)
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = torch.atan2(sinr_cosp, cosr_cosp)
        
        # Pitch (rotation around y-axis)  
        sinp = 2.0 * (w * y - z * x)
        sinp = torch.clamp(sinp, -1.0, 1.0)  # Clamp for numerical stability
        pitch = torch.asin(sinp)
        
        # Fall if tilted more than ~45 degrees (0.78 rad) in either direction
        max_tilt = getattr(self.cfg, 'max_tilt_angle', 0.78)  # ~45 degrees
        fallen_orientation = (torch.abs(roll) > max_tilt) | (torch.abs(pitch) > max_tilt)
        
        # Combined fall detection
        fallen = fallen_height | fallen_orientation

        return fallen, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        """Reset specified environments."""
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        # IMPORTANT: Capture episode lengths BEFORE base class reset (which zeros them)
        episode_lengths_before_reset = self.episode_length_buf[env_ids].clone()

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        # Spread out resets to avoid training spikes
        if len(env_ids) == self.num_envs:
            self.episode_length_buf[:] = torch.randint_like(
                self.episode_length_buf, high=int(self.max_episode_length)
            )

        # Reset action buffers
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0

        # Reset gait tracking
        self._feet_air_time[env_ids] = 0.0
        self._feet_ground_time[env_ids] = 0.0
        self._last_feet_contact[env_ids] = True
        self._step_count[env_ids] = 0.0
        self._step_timer[env_ids] = 0.0

        # Reset arm disturbance with new random parameters
        self._init_arm_disturbance(env_ids)

        # Sample new velocity commands (use curriculum ranges if enabled)
        num_reset = len(env_ids)
        if self._use_curriculum and self._curriculum is not None:
            cmd_ranges = self._curriculum.command_ranges
        else:
            cmd_ranges = self.cfg.command_ranges
            
        vel_x_range = cmd_ranges["lin_vel_x"]
        vel_y_range = cmd_ranges["lin_vel_y"]
        yaw_range = cmd_ranges["ang_vel_z"]
        
        self._commands[env_ids, 0] = (
            torch.rand(num_reset, device=self.device) * (vel_x_range[1] - vel_x_range[0]) + vel_x_range[0]
        )
        self._commands[env_ids, 1] = (
            torch.rand(num_reset, device=self.device) * (vel_y_range[1] - vel_y_range[0]) + vel_y_range[0]
        )
        self._commands[env_ids, 2] = (
            torch.rand(num_reset, device=self.device) * (yaw_range[1] - yaw_range[0]) + yaw_range[0]
        )

        # Reset robot state with optional randomization
        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self._robot.data.default_joint_vel[env_ids].clone()
        default_root_state = self._robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        
        # Apply initial state randomization if enabled
        if self._domain_rand_enabled and getattr(self.cfg, 'init_state_randomization_enabled', False):
            # XY position noise
            pos_noise = getattr(self.cfg, 'init_pos_noise', 0.02)
            default_root_state[:, :2] += torch.randn(num_reset, 2, device=self.device) * pos_noise
            
            # Yaw rotation noise (modify quaternion)
            yaw_noise = getattr(self.cfg, 'init_rot_noise', 0.1)
            yaw_delta = torch.randn(num_reset, device=self.device) * yaw_noise
            # Simple yaw rotation: q = [cos(yaw/2), 0, 0, sin(yaw/2)]
            cos_yaw = torch.cos(yaw_delta / 2)
            sin_yaw = torch.sin(yaw_delta / 2)
            # Quaternion multiply with yaw rotation (w, x, y, z format)
            q_orig = default_root_state[:, 3:7].clone()
            # Simplified: just add noise to yaw component
            default_root_state[:, 3] = q_orig[:, 0] * cos_yaw - q_orig[:, 3] * sin_yaw
            default_root_state[:, 6] = q_orig[:, 0] * sin_yaw + q_orig[:, 3] * cos_yaw
            
            # Joint position noise
            joint_noise = getattr(self.cfg, 'init_joint_noise', 0.05)
            joint_pos[:, self._leg_joint_ids] += (
                torch.randn(num_reset, len(self._leg_joint_ids), device=self.device) * joint_noise
            )
            
            # Initial velocity noise
            vel_noise = getattr(self.cfg, 'init_vel_noise', 0.1)
            default_root_state[:, 7:10] += torch.randn(num_reset, 3, device=self.device) * vel_noise

        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        
        # Apply domain randomization for this reset
        if self._domain_rand_enabled:
            self._randomize_domain_on_reset(env_ids)

        # Log episode stats
        extras = {}
        total_reward = 0.0
        
        # Calculate curriculum metrics before zeroing buffers
        avg_air_time_reward = torch.mean(self._episode_sums["feet_air_time_reward"][env_ids]).item()
        
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            total_reward += episodic_sum_avg.item()
            self._episode_sums[key][env_ids] = 0.0
        
        # Auto-update curriculum if enabled (based on reset stats)
        if self._use_curriculum and self._curriculum is not None:
            # Use episode lengths captured BEFORE reset (stored at top of _reset_idx)
            avg_ep_len = torch.mean(episode_lengths_before_reset.float()).item()
            
            # Update curriculum with current performance
            # Use raw total_reward (not normalized) for progression checks
            self._curriculum.update(
                mean_reward=total_reward,  # Raw reward, not scaled
                mean_episode_length=avg_ep_len,
                max_episode_length=self.max_episode_length,
                mean_air_time_reward=avg_air_time_reward,  # Raw reward sum
            )
            extras.update(self._curriculum.get_curriculum_info())
        
        self.extras["log"] = extras

