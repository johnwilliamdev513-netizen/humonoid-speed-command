import gymnasium as gym

from . import agents, amp_env_cfg, flat_env_cfg

##
# Register Gym environments.
##

gym.register(
    id="Velocity-Flat-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.G1VelocityFlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1VelocityFlatPPORunnerCfg",
    },
)

gym.register(
    id="Velocity-AMP-Flat-G1-v0",
    entry_point="whole_body_tracking.tasks.locomotion.amp_env:LocomotionAmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": amp_env_cfg.G1VelocityAmpFlatEnvCfg,
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
    },
)

gym.register(
    id="Velocity-AMP-Flat-G1-Play-v0",
    entry_point="whole_body_tracking.tasks.locomotion.amp_env:LocomotionAmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": amp_env_cfg.G1VelocityAmpFlatEnvCfg_PLAY,
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
    },
)
