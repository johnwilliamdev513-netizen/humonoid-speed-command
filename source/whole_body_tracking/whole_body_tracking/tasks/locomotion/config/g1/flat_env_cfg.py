"""G1 velocity-command-conditioned locomotion environment configuration."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from whole_body_tracking.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from whole_body_tracking.tasks.locomotion.velocity_env_cfg import LocomotionVelocityEnvCfg

FOOT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]


@configclass
class G1VelocityFlatEnvCfg(LocomotionVelocityEnvCfg):
    """Velocity-command-conditioned locomotion for the full-body Unitree G1."""

    def __post_init__(self):
        super().__post_init__()

        # Robot asset
        self.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Action scale from torque / stiffness ratio (same as the tracking task)
        self.actions.joint_pos.scale = G1_ACTION_SCALE

        # Override foot body names to G1-specific links for gait rewards
        foot_sensor_cfg = SceneEntityCfg("contact_forces", body_names=FOOT_BODY_NAMES)
        foot_asset_cfg = SceneEntityCfg("robot", body_names=FOOT_BODY_NAMES)

        self.rewards.feet_air_time.params["sensor_cfg"] = foot_sensor_cfg
        self.rewards.feet_slide.params["sensor_cfg"] = foot_sensor_cfg
        self.rewards.feet_slide.params["asset_cfg"] = foot_asset_cfg
