# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class AinexStandPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner config for Ainex - optimized for RTX 4090."""
    
    # Optimized for RTX 4090 (24GB VRAM)
    num_steps_per_env = 32  # More steps per rollout for better learning
    max_iterations = 1500
    save_interval = 100
    experiment_name = "ainex_stand"
    run_name = ""
    resume = False
    load_run = None
    load_checkpoint = None
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],  # Larger network for walking
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,  # Smaller entropy for more exploitation
        num_learning_epochs=5,
        num_mini_batches=8,  # More mini-batches for GPU utilization
        learning_rate=1.0e-4,  # Slightly lower LR for stability
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.008,
        max_grad_norm=1.0,
    )

