# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Ainex Phase 1 RL environments."""

import gymnasium as gym

from .ainex_cfg import AINEX_CFG
from .ainex_env import AinexEnv
from .ainex_env_cfg import AinexEnvCfg
from . import agents

__all__ = ["AINEX_CFG", "AinexEnv", "AinexEnvCfg"]

##
# Register Gym environments.
##

gym.register(
    id="Ainex-Stand-v0",
    entry_point=f"{__name__}.ainex_env:AinexEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ainex_env_cfg:AinexEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AinexStandPPORunnerCfg",
    },
)
