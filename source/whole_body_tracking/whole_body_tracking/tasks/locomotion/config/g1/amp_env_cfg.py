"""G1 AMP velocity-command locomotion environment configuration."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from whole_body_tracking.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from whole_body_tracking.tasks.locomotion.amp_env_cfg import LocomotionAmpEnvCfg

FOOT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]


@configclass
class G1VelocityAmpFlatEnvCfg(LocomotionAmpEnvCfg):
    """AMP velocity-command-conditioned locomotion for the full-body Unitree G1.

    Differences from ``G1VelocityFlatEnvCfg``:
    - Uses ``LocomotionAmpEnvCfg`` base (AMP reward set, curriculum, RSI).
    - ``motion_manifest`` must be provided at training time via the training
      script's ``--motion_manifest`` argument (or set directly before ``gym.make``).
    - ``feet_air_time`` is absent (removed in AmpRewardsCfg).
    - ``upper_body_deviation`` is absent (removed in AmpRewardsCfg).
    """

    def __post_init__(self):
        super().__post_init__()

        # --- robot asset ---
        self.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # --- action scale (torque/stiffness ratio, same as tracking task) ---
        self.actions.joint_pos.scale = G1_ACTION_SCALE

        # --- G1 key bodies for AMP observations ---
        self.key_body_names = [
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ]
        self.reference_body = "pelvis"

        # --- foot sensor overrides for feet_slide ---
        foot_sensor_cfg = SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES)
        foot_asset_cfg  = SceneEntityCfg("robot",          body_names=FOOT_BODY_NAMES)
        self.rewards.feet_slide.params["sensor_cfg"] = foot_sensor_cfg
        self.rewards.feet_slide.params["asset_cfg"]  = foot_asset_cfg


@configclass
class G1VelocityAmpFlatEnvCfg_PLAY(G1VelocityAmpFlatEnvCfg):
    """Evaluation variant: fewer envs, wider command range, no curriculum."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.episode_length_s = 40.0

        # Full command range for evaluation
        import math
        import whole_body_tracking.tasks.locomotion.mdp as mdp

        self.commands.base_velocity.ranges = mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 2.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.5, 1.5),
            heading=(-math.pi, math.pi),
        )
        # Keep full command ranges from step 0 (training curriculum would narrow them on reset).
        self.curriculum.widen_velocity_commands = None
        self.curriculum.ramp_push_velocity = None
        # Disable push disturbances during evaluation.
        self.events.push_robot = None
