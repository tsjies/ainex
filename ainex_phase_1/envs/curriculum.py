# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum learning for Ainex walking training.

Curriculum Stages:
    0: Stand still - master balance
    1: Very slow forward (0-0.1 m/s)
    2: Slow forward (0-0.2 m/s)  
    3: Medium forward (0-0.3 m/s)
    4: Fast forward (0-0.5 m/s)
    5: Add lateral movement (±0.1 m/s)
    6: Add turning (±0.3 rad/s)
    7: Full motion (forward + lateral + turning)
"""

from dataclasses import dataclass
import torch


@dataclass
class CurriculumStage:
    """Definition of a curriculum stage."""
    name: str
    lin_vel_x: tuple[float, float]  # (min, max) m/s
    lin_vel_y: tuple[float, float]  # (min, max) m/s
    ang_vel_z: tuple[float, float]  # (min, max) rad/s
    min_reward: float  # Minimum total reward to progress
    min_episode_length: float  # Minimum episode length ratio (0-1)
    min_air_time_reward: float = 0.0 # Minimum air time reward (force lifting feet)


# Define curriculum stages
# min_reward should INCREASE for walking stages to ensure robot actually learns to move
# before progressing (just standing gives ~80 reward, so walking must give MORE)
# Total theoretical max is ~300. Standing perfect is ~160 (alive + height).
CURRICULUM_STAGES = [
    CurriculumStage(
        name="0_stand",
        lin_vel_x=(0.0, 0.0),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(0.0, 0.0),
        min_reward=160.0,      # High requirement for standing stability
        min_episode_length=0.95,  # Reduced from 0.98 - was too strict
        min_air_time_reward=0.0,  # No air time needed for standing
    ),
    CurriculumStage(
        name="1_creep",
        lin_vel_x=(0.0, 0.08),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(0.0, 0.0),
        min_reward=170.0,      # Slightly reduced
        min_episode_length=0.90,
        min_air_time_reward=0.3,  # Slightly reduced threshold
    ),
    CurriculumStage(
        name="2_shuffle",
        lin_vel_x=(0.0, 0.15),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(0.0, 0.0),
        min_reward=175.0,      
        min_episode_length=0.88,
        min_air_time_reward=0.6,  # Gradual increase
    ),
    CurriculumStage(
        name="3_slow_walk",
        lin_vel_x=(0.0, 0.25),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(0.0, 0.0),
        min_reward=180.0,      
        min_episode_length=0.85,
        min_air_time_reward=1.0,
    ),
    CurriculumStage(
        name="4_walk",
        lin_vel_x=(0.0, 0.35),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(0.0, 0.0),
        min_reward=185.0,      
        min_episode_length=0.82,
        min_air_time_reward=1.5,
    ),
    CurriculumStage(
        name="5_lateral",
        lin_vel_x=(0.0, 0.30),
        lin_vel_y=(-0.15, 0.15),
        ang_vel_z=(0.0, 0.0),
        min_reward=180.0,      
        min_episode_length=0.78,
        min_air_time_reward=1.5,
    ),
    CurriculumStage(
        name="6_turning",
        lin_vel_x=(0.0, 0.30),
        lin_vel_y=(-0.15, 0.15),
        ang_vel_z=(-0.5, 0.5),
        min_reward=175.0,      
        min_episode_length=0.75,
        min_air_time_reward=1.0,
    ),
]


class WalkingCurriculum:
    """Manages curriculum progression for walking training."""

    def __init__(
        self,
        num_envs: int,
        device: str,
        stages: list[CurriculumStage] = None,
        progress_window: int = 200,  # Average over enough episodes for stable metrics
    ):
        self.num_envs = num_envs
        self.device = device
        self.stages = stages or CURRICULUM_STAGES
        self.progress_window = progress_window
        
        # Current stage
        self.current_stage_idx = 0
        
        # Tracking metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_air_time_rewards = []
        self.total_episodes = 0
        
        # Progress tracking
        self.stage_start_episode = 0
        
        print(f"[Curriculum] Initialized with {len(self.stages)} stages")
        self._print_stage()

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self.current_stage_idx]

    @property
    def command_ranges(self) -> dict:
        """Get current command ranges for environment."""
        stage = self.current_stage
        return {
            "lin_vel_x": stage.lin_vel_x,
            "lin_vel_y": stage.lin_vel_y,
            "ang_vel_z": stage.ang_vel_z,
        }

    def _print_stage(self):
        stage = self.current_stage
        print(f"[Curriculum] Stage {self.current_stage_idx}: {stage.name}")
        print(f"  vel_x: {stage.lin_vel_x}, vel_y: {stage.lin_vel_y}, ang_z: {stage.ang_vel_z}")
        print(f"  progress requires: reward>{stage.min_reward}, ep_len>{stage.min_episode_length*100:.0f}%, air_rew>{stage.min_air_time_reward}")

    def set_stage(self, stage_idx: int):
        """Set the current curriculum stage directly.
        
        Args:
            stage_idx: Stage index (0 to len(stages)-1)
        """
        if stage_idx < 0 or stage_idx >= len(self.stages):
            print(f"[Curriculum] WARNING: Invalid stage {stage_idx}, keeping stage {self.current_stage_idx}")
            return
        
        self.current_stage_idx = stage_idx
        self.stage_start_episode = self.total_episodes
        self.episode_rewards.clear()
        self.episode_lengths.clear()
        self.episode_air_time_rewards.clear()
        
        print(f"[Curriculum] Manually set to stage {stage_idx}")
        self._print_stage()

    def update(self, mean_reward: float, mean_episode_length: float, max_episode_length: int, mean_air_time_reward: float = 0.0) -> bool:
        """Update curriculum based on training metrics.
        
        Args:
            mean_reward: Mean reward from recent episodes
            mean_episode_length: Mean episode length
            max_episode_length: Maximum possible episode length
            mean_air_time_reward: Mean air time reward
            
        Returns:
            True if stage advanced, False otherwise
        """
        self.total_episodes += 1
        self.episode_rewards.append(mean_reward)
        self.episode_lengths.append(mean_episode_length / max_episode_length)
        self.episode_air_time_rewards.append(mean_air_time_reward)
        
        # Keep only recent history
        if len(self.episode_rewards) > self.progress_window:
            self.episode_rewards.pop(0)
            self.episode_lengths.pop(0)
            self.episode_air_time_rewards.pop(0)
        
        # Check if ready to progress (need enough data for stable averaging)
        if len(self.episode_rewards) < self.progress_window:
            return False
        
        # Check progression criteria
        avg_reward = sum(self.episode_rewards) / len(self.episode_rewards)
        avg_ep_len = sum(self.episode_lengths) / len(self.episode_lengths)
        avg_air_time = sum(self.episode_air_time_rewards) / len(self.episode_air_time_rewards)
        
        stage = self.current_stage
        if (avg_reward >= stage.min_reward and 
            avg_ep_len >= stage.min_episode_length and
            avg_air_time >= stage.min_air_time_reward):
            return self._advance_stage()
        
        return False

    def _advance_stage(self) -> bool:
        """Advance to next curriculum stage."""
        if self.current_stage_idx >= len(self.stages) - 1:
            print("[Curriculum] Already at final stage!")
            return False
        
        self.current_stage_idx += 1
        self.stage_start_episode = self.total_episodes
        self.episode_rewards.clear()
        self.episode_lengths.clear()
        self.episode_air_time_rewards.clear()
        
        print(f"\n{'='*60}")
        print(f"[Curriculum] ADVANCING TO STAGE {self.current_stage_idx}!")
        print(f"{'='*60}")
        self._print_stage()
        
        return True

    def get_curriculum_info(self) -> dict:
        """Get info for logging (only numeric values for TensorBoard)."""
        avg_reward = sum(self.episode_rewards) / len(self.episode_rewards) if self.episode_rewards else 0
        avg_ep_len = sum(self.episode_lengths) / len(self.episode_lengths) if self.episode_lengths else 0
        avg_air_time = sum(self.episode_air_time_rewards) / len(self.episode_air_time_rewards) if self.episode_air_time_rewards else 0
        
        # Only return numeric values (strings break TensorBoard logging)
        return {
            "curriculum/stage": float(self.current_stage_idx),
            "curriculum/avg_reward": float(avg_reward),
            "curriculum/avg_ep_length_ratio": float(avg_ep_len),
            "curriculum/avg_air_time_reward": float(avg_air_time),
            "curriculum/vel_x_max": float(self.current_stage.lin_vel_x[1]),
            "curriculum/vel_y_max": float(self.current_stage.lin_vel_y[1]),
            "curriculum/ang_z_max": float(self.current_stage.ang_vel_z[1]),
        }
