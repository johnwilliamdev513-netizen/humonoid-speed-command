"""Evaluate a trained G1 AMP velocity-locomotion policy with skrl.

Usage
-----
python scripts/skrl/play.py \\
    --task Velocity-AMP-Flat-G1-Play-v0 \\
    --checkpoint logs/skrl/g1_amp_velocity/<run>/checkpoints/agent_xxxxx.pt \\
    --motion_manifest path/to/walk_fwd.npz ...
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate a trained G1 AMP locomotion policy.")
parser.add_argument("--video",        action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=400)
parser.add_argument("--num_envs",     type=int, default=None)
parser.add_argument("--task",         type=str, default="Velocity-AMP-Flat-G1-Play-v0")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False,
    help="Disable fabric and use USD I/O operations."
)

cli_args.add_skrl_amp_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import pathlib

import gymnasium as gym
import torch

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import whole_body_tracking.tasks  # noqa: F401


def _resolve_manifest_from_checkpoint(checkpoint_path: str) -> list[str] | str | None:
    """Try to recover the motion manifest from env.yaml saved alongside a checkpoint."""
    env_yaml = pathlib.Path(checkpoint_path).parent.parent / "params" / "env.yaml"
    if env_yaml.is_file():
        from isaaclab.utils.io import load_yaml
        d = load_yaml(str(env_yaml))
        manifest = d.get("motion_manifest")
        if manifest:
            return manifest
    return None


@hydra_task_config(args_cli.task, "skrl_amp_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: dict):
    """Evaluate with skrl AMP agent."""

    if args_cli.checkpoint is None:
        raise ValueError("--checkpoint is required for evaluation.")

    # ---- motion manifest ----
    manifest = cli_args.resolve_motion_manifest(args_cli.motion_manifest)
    if manifest is None:
        manifest = _resolve_manifest_from_checkpoint(args_cli.checkpoint)
    if manifest is None:
        raise ValueError(
            "No motion manifest found. Pass --motion_manifest or use a checkpoint "
            "whose params/env.yaml records motion_manifest."
        )
    env_cfg.motion_manifest = manifest

    # ---- overrides ----
    if args_cli.num_envs:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    agent_cfg["trainer"]["close_environment_at_exit"] = False

    # Disable recording in eval (runner won't train).
    log_dir = os.path.dirname(args_cli.checkpoint)

    # ---- env ----
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos", "play"),
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
    env = SkrlVecEnvWrapper(env, ml_framework="torch")

    # ---- load agent (policy only) ----
    from skrl.utils.runner.torch import Runner
    runner = Runner(env, agent_cfg)
    print(f"[INFO] Loading checkpoint: {args_cli.checkpoint}")
    runner.agent.load(args_cli.checkpoint)
    runner.agent.set_running_mode("eval")

    policy = runner.agent.policy

    # ---- export ONNX ----
    export_dir = os.path.join(log_dir, "exported")
    os.makedirs(export_dir, exist_ok=True)
    try:
        _export_amp_policy_onnx(env.unwrapped, policy, export_dir)
    except Exception as exc:
        print(f"[WARN] ONNX export skipped: {exc}")

    # ---- rollout ----
    obs, _ = env.reset()
    timestep = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            actions, _, _ = policy.act({"states": obs}, role="policy")
            obs, _, terminated, truncated, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            if timestep >= args_cli.video_length:
                break

    env.close()


def _export_amp_policy_onnx(unwrapped_env, policy, path: str) -> None:
    """Export the AMP actor as a plain ONNX model (policy obs -> joint pos targets)."""
    import torch.nn as nn

    obs_size = unwrapped_env.observation_space["policy"].shape[0]
    dummy_obs = torch.zeros(1, obs_size, device="cpu")

    class _PolicyWrapper(nn.Module):
        def __init__(self, p):
            super().__init__()
            self._p = p.to("cpu")

        def forward(self, obs):
            out, _, _ = self._p.act({"states": obs}, role="policy")
            return out

    wrapper = _PolicyWrapper(policy)
    wrapper.eval()
    torch.onnx.export(
        wrapper,
        dummy_obs,
        os.path.join(path, "policy.onnx"),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=11,
        export_params=True,
    )
    print(f"[INFO] Policy exported to {path}/policy.onnx")


if __name__ == "__main__":
    main()
    simulation_app.close()
