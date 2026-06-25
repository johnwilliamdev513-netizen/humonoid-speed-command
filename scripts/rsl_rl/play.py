"""Script to play a checkpoint of an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Evaluate a trained RSL-RL agent.")
parser.add_argument("--video", action="store_true", default=False, help="Record a video during evaluation.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--motion_file",
    type=str,
    nargs="+",
    default=None,
    help=(
        "One or more paths to motion .npz files, or a directory whose *.npz files are all loaded. "
        "Mix files and directories freely."
    ),
)
parser.add_argument(
    "--show_vectors",
    action="store_true",
    default=False,
    help="Show debug visualization frames (motion targets and contact forces). Hidden by default for clean recordings.",
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import pathlib
import torch

from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.sim.simulation_cfg import RenderCfg
from isaaclab.sim.utils import change_prim_property
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, retrieve_file_path
from isaaclab.utils.dict import print_dict
from pxr import Gf, Sdf
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx


# HDR sky used for playback visuals.
PLAY_SKY_HDR = f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"
PLAY_GROUND_COLOR = (0.21, 0.21, 0.23)


def configure_play_visuals(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, show_vectors: bool) -> None:
    """Configure playback visuals: cinematic look by default, optional debug markers."""
    if hasattr(env_cfg, "commands"):
        if hasattr(env_cfg.commands, "motion"):
            env_cfg.commands.motion.debug_vis = show_vectors
        if hasattr(env_cfg.commands, "base_velocity"):
            env_cfg.commands.base_velocity.debug_vis = show_vectors
    if hasattr(env_cfg.scene, "contact_forces") and env_cfg.scene.contact_forces is not None:
        env_cfg.scene.contact_forces.debug_vis = show_vectors

    # Higher-quality RTX settings for recordings and interactive play.
    env_cfg.sim.render = RenderCfg(
        rendering_mode="quality",
        enable_reflections=True,
        enable_global_illumination=True,
        enable_ambient_occlusion=True,
        enable_shadows=True,
        antialiasing_mode="DLAA",
        dlss_mode=2,
        samples_per_pixel=2,
    )

    env_cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=PLAY_GROUND_COLOR,
        opacity=1.0,
    )

    # Image-based outdoor lighting: visible sky + soft sun (avoid blown-out whites).
    env_cfg.scene.sky_light.spawn = sim_utils.DomeLightCfg(
        intensity=550.0,
        texture_file=PLAY_SKY_HDR,
        visible_in_primary_ray=True,
    )
    env_cfg.scene.light.spawn = sim_utils.DistantLightCfg(
        color=(1.0, 0.96, 0.90),
        intensity=700.0,
        angle=3.0,
    )

    env_cfg.viewer.eye = (4.5, 4.5, 2.2)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.75)


def apply_play_stage_visuals(stage) -> None:
    """Tint the built-in ground plane pale black and keep it fully opaque."""
    terrain_path = "/World/ground/terrain"
    grid_shader = f"{terrain_path}/Looks/theGrid/Shader.inputs"

    change_prim_property(
        prop_path=f"{grid_shader}:diffuse_tint",
        value=Gf.Vec3f(*PLAY_GROUND_COLOR),
        stage=stage,
        type_to_create_if_not_exist=Sdf.ValueTypeNames.Color3f,
    )
    # Required for the default grid plane shader to show a solid tint instead of the wireframe texture.
    change_prim_property(
        prop_path=f"{grid_shader}:albedo_add",
        value=1.0,
        stage=stage,
        type_to_create_if_not_exist=Sdf.ValueTypeNames.Float,
    )
    change_prim_property(
        prop_path=f"{grid_shader}:opacity",
        value=1.0,
        stage=stage,
        type_to_create_if_not_exist=Sdf.ValueTypeNames.Float,
    )


def resolve_motion_file(motion_file_cli: list[str] | None, resume_path: str) -> str | list[str]:
    """Resolve motion file(s) from CLI args or the saved training log.

    CLI entries may be individual ``.npz`` files **or directories** — directories
    are expanded to all ``*.npz`` files they contain (via
    :func:`cli_args.resolve_motion_paths`).

    Returns a single path string when only one file resolves, or a list otherwise.
    """
    if motion_file_cli is not None:
        resolved = cli_args.resolve_motion_paths(motion_file_cli)
        print(f"[INFO]: Loading {len(resolved)} motion clip(s): {resolved}")
        return resolved[0] if len(resolved) == 1 else resolved

    env_yaml_path = pathlib.Path(resume_path).parent / "params" / "env.yaml"
    if env_yaml_path.is_file():
        from isaaclab.utils.io import load_yaml

        env_dict = load_yaml(str(env_yaml_path))
        motion_file = env_dict.get("commands", {}).get("motion", {}).get("motion_file")
        if motion_file:
            raw = motion_file if isinstance(motion_file, list) else [motion_file]
            valid = [f for f in raw if pathlib.Path(f).is_file()]
            missing = [f for f in raw if not pathlib.Path(f).is_file()]
            if missing:
                print(f"[WARN]: Motion file(s) from training log not found: {missing}")
            if valid:
                return valid[0] if len(valid) == 1 else valid

    raise ValueError(
        "No motion file found. Pass --motion_file (file, directory, or mix), "
        "or use a checkpoint whose params/env.yaml records the original motion_file."
    )


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Evaluate a trained RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.scene.env_spacing = 5.0
    env_cfg.episode_length_s = 30.0

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.checkpoint:
        # Direct path (e.g. logs\rsl_rl\...\model_2000.pt) — do not treat as a regex pattern.
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    if hasattr(env_cfg.commands, "motion"):
        motion_file = resolve_motion_file(args_cli.motion_file, resume_path)
        env_cfg.commands.motion.motion_file = motion_file
        print(f"[INFO]: Using motion file: {motion_file}")

    configure_play_visuals(env_cfg, show_vectors=args_cli.show_vectors)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # apply_play_stage_visuals(env.unwrapped.sim.stage)

    log_dir = os.path.dirname(resume_path)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during evaluation.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to ONNX with embedded deployment metadata
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    if "motion" in env.unwrapped.command_manager.active_terms:
        export_motion_policy_as_onnx(
            env.unwrapped,
            ppo_runner.alg.policy,
            path=export_model_dir,
            filename="policy.onnx",
        )
    else:
        from isaaclab_rl.rsl_rl import export_policy_as_onnx

        export_policy_as_onnx(ppo_runner.alg.policy, path=export_model_dir, filename="policy.onnx")

    attach_onnx_metadata(env.unwrapped, run_path=resume_path, path=export_model_dir, filename="policy.onnx")

    # reset environment
    obs = env.get_observations()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
