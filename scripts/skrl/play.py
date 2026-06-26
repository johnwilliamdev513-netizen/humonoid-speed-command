"""Evaluate a trained G1 AMP velocity-locomotion policy with skrl.

Usage
-----
python scripts/skrl/play.py \\
    --task Velocity-AMP-Flat-G1-Play-v0 \\
    --num_envs 4

Omit ``--checkpoint`` to load the latest ``agent_*.pt`` under
``logs/skrl/g1_amp_velocity/``.  You may also pass a run directory, a
``checkpoints/`` directory, or a specific ``.pt`` file.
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


@hydra_task_config(args_cli.task, "skrl_amp_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: dict):
    """Evaluate with skrl AMP agent."""

    log_root = os.path.abspath(
        os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"])
    )
    checkpoint_path = cli_args.resolve_checkpoint_path(
        args_cli.checkpoint,
        log_root=log_root,
        load_run=args_cli.load_run,
    )
    print(f"[INFO] Loading experiment from directory: {log_root}")
    print(f"[INFO] Loading checkpoint: {checkpoint_path}")

    # ---- tracking checkpoint (frozen low level) ----
    if args_cli.tracking_checkpoint is not None:
        env_cfg.tracking_checkpoint = os.path.abspath(args_cli.tracking_checkpoint)

    # ---- motion manifest ----
    manifest = cli_args.resolve_motion_manifest(args_cli.motion_manifest)
    if manifest is not None:
        env_cfg.motion_manifest = manifest
    else:
        print(
            "[INFO] No --motion_manifest: skipping clip load and RSI; "
            "using random velocity commands from the command manager."
        )
        env_cfg.motion_manifest = None
        env_cfg.rsi_fraction = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (5.0, 5.0)
        # Play only needs the policy; AMP motion/replay buffers require reference clips.
        agent_cfg.pop("motion_dataset", None)
        agent_cfg.pop("reply_buffer", None)

    # ---- overrides ----
    if args_cli.num_envs:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    agent_cfg["trainer"]["close_environment_at_exit"] = False

    # Run root: .../<run>/checkpoints/agent_*.pt -> .../<run>/
    ckpt_parent = pathlib.Path(checkpoint_path).parent
    log_dir = str(ckpt_parent.parent if ckpt_parent.name == "checkpoints" else ckpt_parent)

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
    # Runner/agent init would otherwise create a fresh timestamped run under
    # agent_cfg["experiment"]["directory"] (g1_amp_velocity/) with TensorBoard
    # events and a checkpoints/ folder — only needed during training.
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

    from skrl.utils.runner.torch import Runner
    runner = Runner(env, agent_cfg)
    runner.agent.load(checkpoint_path)
    runner.agent.set_running_mode("eval")

    # ---- export policy.pt + policy.onnx ----
    # NOTE: exports only the HIGH-LEVEL actor (obs -> 64-dim reference).
    # Full deployment requires both exported policy AND the frozen tracking
    # checkpoint (env_cfg.tracking_checkpoint / --tracking_checkpoint).
    export_dir = os.path.join(log_dir, "exported")
    os.makedirs(export_dir, exist_ok=True)
    try:
        _export_amp_policy(env.unwrapped, runner.agent, export_dir)
    except Exception as exc:
        print(f"[WARN] Policy export skipped: {exc}")

    # ---- rollout ----
    obs, _ = env.reset()
    timestep = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            actions, _, act_info = runner.agent.act(obs, timestep=timestep, timesteps=0)
            actions = act_info.get("mean_actions", actions)
            obs, _, _, _, _ = env.step(actions)
        timestep += 1
        if args_cli.video and timestep >= args_cli.video_length:
            break

    env.close()


def _export_amp_policy(unwrapped_env, agent, export_dir: str) -> None:
    """Export the AMP actor as TorchScript and ONNX (policy obs -> mean actions)."""
    import copy
    import torch.nn as nn

    # Use single-env space: batched observation_space is (num_envs, obs_dim).
    obs_size = unwrapped_env.single_observation_space["policy"].shape[0]
    device = agent.device
    policy = agent.policy
    preprocessor = agent._state_preprocessor

    # Materialize lazy layers on the agent device before deep-copying for export.
    with torch.inference_mode():
        dummy = torch.zeros(1, obs_size, device=device)
        states = preprocessor(dummy)
        policy.act({"states": states}, role="policy")

    class _PolicyExport(nn.Module):
        def __init__(self, preprocessor, policy):
            super().__init__()
            # Deep-copy so export does not move the live agent modules off CUDA.
            self.preprocessor = copy.deepcopy(preprocessor)
            self.policy = copy.deepcopy(policy)

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            states = self.preprocessor(obs)
            _, _, outputs = self.policy.act({"states": states}, role="policy")
            return outputs["mean_actions"]

    module = _PolicyExport(preprocessor, policy).cpu().eval()
    dummy_cpu = torch.zeros(1, obs_size)

    pt_path = os.path.join(export_dir, "policy.pt")
    try:
        traced = torch.jit.script(module)
    except Exception:
        traced = torch.jit.trace(module, dummy_cpu)
    traced.save(pt_path)
    print(f"[INFO] Policy exported to {pt_path}")

    onnx_path = os.path.join(export_dir, "policy.onnx")
    torch.onnx.export(
        module,
        dummy_cpu,
        onnx_path,
        input_names=["obs"],
        output_names=["actions"],
        opset_version=11,
        export_params=True,
    )
    print(f"[INFO] Policy exported to {onnx_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
