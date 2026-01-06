# Copyright (c) 2024, Ainex Project
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Ainex humanoid robot.

Joint groups:
- Legs (12 DOF, trained): l/r_hip_yaw, l/r_hip_roll, l/r_hip_pitch, l/r_knee, l/r_ank_pitch, l/r_ank_roll
- Arms (10 DOF, fixed): l/r_sho_pitch, l/r_sho_roll, l/r_el_pitch, l/r_el_yaw, l/r_gripper
- Head (2 DOF, fixed): head_pan, head_tilt
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg


def _get_ainex_usd_path() -> str:
    """Get the path to the Ainex USD file (floating base version)."""
    return os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "robot", "Ainex_floating", "ainex_floating.usd"
    )


# Leg joint names pattern (12 joints)
LEG_JOINT_NAMES = [
    "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ank_pitch", "l_ank_roll",
    "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ank_pitch", "r_ank_roll",
]

# Arm joint names pattern (10 joints)
ARM_JOINT_NAMES = [
    "l_sho_pitch", "l_sho_roll", "l_el_pitch", "l_el_yaw", "l_gripper",
    "r_sho_pitch", "r_sho_roll", "r_el_pitch", "r_el_yaw", "r_gripper",
]

# Head joint names pattern (2 joints)
HEAD_JOINT_NAMES = ["head_pan", "head_tilt"]


AINEX_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_get_ainex_usd_path(),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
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
        pos=(0.0, 0.0, 0.12),  # Slightly above settled height (0.09m) - will drop and settle
        joint_pos={
            # All joints start at 0 (standing pose)
            ".*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # Legs: trained via RL - moderate stiffness/damping for position control
        "legs": ImplicitActuatorCfg(
            joint_names_expr=["[lr]_hip_.*", "[lr]_knee", "[lr]_ank_.*"],
            effort_limit=6.0,  # From URDF: 6 Nm
            stiffness={
                "[lr]_hip_.*": 40.0,
                "[lr]_knee": 40.0,
                "[lr]_ank_.*": 30.0,
            },
            damping={
                "[lr]_hip_.*": 2.0,
                "[lr]_knee": 2.0,
                "[lr]_ank_.*": 1.5,
            },
        ),
        # Arms: random disturbance movements - moderate stiffness to follow targets
        "arms": ImplicitActuatorCfg(
            joint_names_expr=["[lr]_sho_.*", "[lr]_el_.*", "[lr]_gripper"],
            effort_limit=6.0,
            stiffness={".*": 40.0},  # Moderate stiffness to follow random targets
            damping={".*": 4.0},  # Moderate damping for smooth motion
        ),
        # Head: fixed - high stiffness
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head_.*"],
            effort_limit=6.0,
            stiffness={".*": 100.0},
            damping={".*": 10.0},
        ),
    },
)
"""Configuration for the Ainex humanoid robot with legs trained, arms/head fixed."""

