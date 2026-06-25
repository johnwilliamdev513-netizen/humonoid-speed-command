"""AMP environment configuration for the velocity-command-conditioned locomotion task.

``LocomotionAmpEnvCfg`` extends ``LocomotionVelocityEnvCfg`` with:
- AMP-specific fields (motion manifest, key body names, obs history length).
- Revised ``RewardsCfg``: removes ``upper_body_deviation`` and ``feet_air_time``
  (style is now supplied by the AMP discriminator).
- ``AmpCurriculumCfg``: command-range widening terms and domain-randomisation
  ramp so training progresses through four stages.
"""

from __future__ import annotations

import math
from dataclasses import MISSING

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import whole_body_tracking.tasks.locomotion.mdp as mdp
from whole_body_tracking.tasks.locomotion.velocity_env_cfg import LocomotionVelocityEnvCfg


# ---------------------------------------------------------------------------
# AMP reward configuration
# (upper_body_deviation and feet_air_time removed; style comes from the disc.)
# ---------------------------------------------------------------------------

@configclass
class AmpRewardsCfg:
    """Reward terms for the AMP locomotion task.

    Compared to the vanilla locomotion rewards:
    - ``upper_body_deviation`` is removed (arms now move naturally via AMP).
    - ``feet_air_time`` is removed (gait timing comes from the AMP prior).
    - All other terms are kept with identical weights.
    """

    # --- command tracking ---
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=0.5,
        params={"command_name": "base_velocity", "std": 0.25},
    )

    # --- base motion penalties ---
    lin_vel_z_l2     = RewTerm(func=mdp.lin_vel_z_l2,       weight=-2.0)
    ang_vel_xy_l2    = RewTerm(func=mdp.ang_vel_xy_l2,      weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)

    # --- action smoothness ---
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-2)

    # --- joint safety ---
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )

    # --- contact penalties (non-foot bodies) ---
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)"
                    r"(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )

    # --- foot sliding penalty (kept; physically meaningful, not a style hack) ---
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
            ),
        },
    )


# ---------------------------------------------------------------------------
# Curriculum configuration
# ---------------------------------------------------------------------------

@configclass
class AmpCurriculumCfg:
    """Four-stage command-range curriculum for AMP locomotion.

    Stage 0 (iterations 0–2000):
        Narrow command ranges; robot learns to stand and take small steps.
        (Set by ``widen_velocity_commands`` starting narrow, ramping to full.)
    Stage 1 (iterations 2000–5000):
        Command ranges expand to the full task envelope.
    Stage 2 (iterations 5000–7500):
        Domain randomisation and push disturbances are ramped in.
    Stage 3 (iterations 7500+):
        Full ranges with Run regime; style/task weight held at configured values.
    """

    widen_velocity_commands = CurrTerm(
        func=mdp.widen_velocity_commands,
        params={
            "num_steps": 3000,
            "x_final": 1.0,
            "y_final": 0.5,
            "z_final": 1.0,
            "x_init":  0.5,
            "y_init":  0.3,
            "z_init":  0.5,
        },
    )

    ramp_push_velocity = CurrTerm(
        func=mdp.ramp_push_velocity,
        params={
            "start_step": 5000,
            "ramp_steps": 2500,
            "final_xy":   0.5,
            "final_z":    0.2,
            "final_rot":  0.52,
        },
    )


# ---------------------------------------------------------------------------
# Main AMP env config
# ---------------------------------------------------------------------------

@configclass
class LocomotionAmpEnvCfg(LocomotionVelocityEnvCfg):
    """Velocity-command locomotion env config augmented with AMP fields.

    Robot-specific subclasses must set:
    - ``scene.robot``
    - ``actions.joint_pos.scale``
    - ``motion_manifest``       — list[str] of NPZ clip paths, or a JSON manifest.
    - ``rewards.feet_slide.*``  — override foot body names.
    """

    # ------------------------------------------------------------------
    # AMP-specific fields
    # ------------------------------------------------------------------

    # Path(s) to curated per-class NPZ clips, or a JSON manifest file.
    # Set by the robot-specific subclass or by the training script.
    motion_manifest: list[str] | str = MISSING

    # Name of the root/reference body used to build AMP observations.
    reference_body: str = "pelvis"

    # Four key bodies whose root-relative positions enter the AMP obs.
    # Set to MISSING here; concrete values are provided by robot-specific subclass
    # (or by __post_init__ below which sets sensible G1 defaults).
    key_body_names: list = MISSING

    # Number of consecutive AMP frames stacked into one discriminator input.
    num_amp_observations: int = 2

    # Per-frame AMP observation dimensionality.
    # 29 dof_pos + 29 dof_vel + 1 height + 6 tang/norm + 3 lin_vel + 3 ang_vel
    # + 4*3 key_body_pos_rel = 83
    amp_observation_space: int = 83

    # Fraction of resets that use Reference State Init from the motion clips.
    rsi_fraction: float = 0.5

    # Mirror-augment every clip (doubles the dataset).
    amp_mirror_augmentation: bool = True

    # ------------------------------------------------------------------
    # Override rewards and curriculum
    # ------------------------------------------------------------------

    rewards: AmpRewardsCfg = AmpRewardsCfg()
    curriculum: AmpCurriculumCfg = AmpCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        # Default key bodies (G1-specific; robot subclass can override).
        if self.key_body_names is MISSING:
            self.key_body_names = [
                "left_wrist_yaw_link",
                "right_wrist_yaw_link",
                "left_ankle_roll_link",
                "right_ankle_roll_link",
            ]

        # Stage-0 command ranges: narrow to help early training.
        # These are widened programmatically by the curriculum or by the
        # training script once the policy is stable.
        self.commands.base_velocity.ranges = mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5),
            lin_vel_y=(-0.3, 0.3),
            ang_vel_z=(-0.5, 0.5),
            heading=(-math.pi, math.pi),
        )
