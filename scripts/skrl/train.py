"""Train the G1 AMP velocity-locomotion policy with skrl.

Usage
-----
python scripts/skrl/train.py \\
    --task Velocity-AMP-Flat-G1-v0 \\
    --motion_manifest path/to/walk_fwd.npz path/to/run.npz ... \\
    --headless

Pass ``--motion_manifest`` with one or more of:
  * individual .npz file paths
  * a directory (all *.npz inside are loaded)
  * a single .json manifest file (``{"clips": [{"path": "...", "weight": 1.0}, ...]}``).

Training stages (controlled via curriculum / manual weight override):
  Stage 0 (narrow commands):     ~0–2 000 iter
  Stage 1 (full command ranges): ~2 000–5 000 iter
  Stage 2 (domain-rand ramp):    ~5 000–7 500 iter
  Stage 3 (full run regime):     ~7 500+ iter
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip  (local to scripts/skrl/)

# ---- argument parsing ----
parser = argparse.ArgumentParser(description="Train a G1 AMP locomotion policy with skrl.")
parser.add_argument("--video",          action="store_true", default=False)
parser.add_argument("--video_length",   type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs",       type=int, default=None)
parser.add_argument("--task",           type=str, default="Velocity-AMP-Flat-G1-v0")
parser.add_argument(
    "--stage",
    type=int,
    default=1,
    choices=[0, 1, 2, 3],
    help="Training stage index (0=narrow cmds, 1=full, 2=DR ramp, 3=run). Sets task/style weights.",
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
import random
from datetime import datetime

import gymnasium as gym
import skrl
import torch
from packaging import version

SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    raise SystemExit(1)

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import whole_body_tracking.tasks  # noqa: F401  registers all envs
from whole_body_tracking.utils.skrl_runner import AmpRunner

# ---- per-stage AMP reward weights ----
# Task-heavy early so velocity tracking is learned before style dominates.
# Numerically, the discriminator reward signal is ~48× larger than the raw
# task signal even after these corrections (disc_scale=0.5, w_style=0.3),
# so keeping task weight high in Stages 0–1 is essential.
#
# Stage 2 stays at (0.60, 0.40) — same as stage 1 — rather than dropping
# task weight to 0.55.  Under domain randomisation the effective style reward
# degrades (policy motion diverges from clean reference clips), so back-
# calculating: combined = 0.55×0.051 + 0.45×0.298 = 0.162 vs the stage-1
# baseline of 0.174.  Holding task weight at 0.60 keeps the optimiser
# focused on velocity tracking while DR ramps in; style pressure is reduced
# via discriminator_reward_scale (0.7→0.5) instead.
_STAGE_WEIGHTS = {
    0: (0.7, 0.3),   # narrow cmds: robot must walk before style matters
    1: (0.6, 0.4),   # full cmd range: still task-heavy
    2: (0.6, 0.4),   # DR ramp: hold task weight; style pressure via disc scale
    3: (0.55, 0.45), # mature policy: balanced (was 0.5/0.5, more conservative)
}

# ---- per-stage command ranges ----
# Stage 2 narrows lateral range from ±0.5 → ±0.3 m/s.
# vel_err_y / E[|cmd_y|] = 0.132 / 0.25 = 53% at ±0.5 (twice the forward error ratio).
# At ±0.3: E[|cmd_y|] → 0.15 m/s → error ratio = 0.132/0.15 = 88%, which forces
# the policy to genuinely reduce lateral error rather than settling for 53%.
# The widen_velocity_commands curriculum y_final is also capped at 0.3 for stage 2
# (see override below in main()), so the curriculum doesn't silently re-widen it.
# Stage 3 restores the full ±0.5 once the policy is robust.
import math
_STAGE_CMD_RANGES = {
    0: dict(lin_vel_x=(-0.5, 0.5), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.5, 0.5)),
    1: dict(lin_vel_x=(-1.0, 2.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.5, 1.5)),
    2: dict(lin_vel_x=(-1.0, 2.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.5, 1.5)),
    3: dict(lin_vel_x=(-1.0, 2.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.5, 1.5)),
}


@hydra_task_config(args_cli.task, "skrl_amp_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: dict):
    """Train with skrl AMP agent."""

    # ---- resolve tracking checkpoint (frozen low level) ----
    if args_cli.tracking_checkpoint is not None:
        env_cfg.tracking_checkpoint = os.path.abspath(args_cli.tracking_checkpoint)

    # ---- resolve motion manifest ----
    manifest = cli_args.resolve_motion_manifest(args_cli.motion_manifest)
    if manifest is None:
        raise ValueError(
            "--motion_manifest is required for the AMP task. "
            "Pass one or more .npz paths, a directory, or a .json manifest."
        )
    env_cfg.motion_manifest = manifest

    # ---- apply stage overrides ----
    stage = args_cli.stage
    w_task, w_style = _STAGE_WEIGHTS[stage]
    agent_cfg["agent"]["task_reward_weight"]  = w_task
    agent_cfg["agent"]["style_reward_weight"] = w_style

    cmd_ranges = _STAGE_CMD_RANGES[stage]
    import whole_body_tracking.tasks.locomotion.mdp as mdp
    env_cfg.commands.base_velocity.ranges = mdp.UniformVelocityCommandCfg.Ranges(
        **cmd_ranges, heading=(-math.pi, math.pi)
    )

    # Stage 2: cap the curriculum y_final at 0.3 to match _STAGE_CMD_RANGES[2].
    # Without this, widen_velocity_commands still widens lateral to y_final=0.5,
    # undoing the narrowed command range set above.
    if stage == 2:
        env_cfg.curriculum.widen_velocity_commands.params["y_final"] = 0.3
        env_cfg.curriculum.widen_velocity_commands.params["y_init"]  = 0.2

    # ---- generic overrides ----
    if args_cli.num_envs:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations:
        agent_cfg["trainer"]["timesteps"] = (
            args_cli.max_iterations * agent_cfg["agent"]["rollouts"]
        )
    seed = args_cli.seed if args_cli.seed is not None else agent_cfg.get("seed", 42)
    if seed == -1:
        seed = random.randint(0, 10000)
    agent_cfg["seed"] = seed
    env_cfg.seed = seed
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device

    agent_cfg["trainer"]["close_environment_at_exit"] = False

    # ---- logging ----
    log_root = os.path.abspath(
        os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"])
    )
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_amp_stage{stage}"
    exp_name = agent_cfg["agent"]["experiment"].get("experiment_name", "")
    if exp_name:
        log_dir += f"_{exp_name}"
    agent_cfg["agent"]["experiment"]["directory"]       = log_root
    agent_cfg["agent"]["experiment"]["experiment_name"] = log_dir
    log_dir = os.path.join(log_root, log_dir)

    # ---- create & wrap env ----
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos", "train"),
            step_trigger=lambda step: step % args_cli.video_interval == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
    env = SkrlVecEnvWrapper(env, ml_framework="torch")

    # ---- dump configs ----
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"),   env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # ---- runner ----
    runner = AmpRunner(env, agent_cfg)
    if args_cli.checkpoint:
        print(f"[INFO] Resuming from checkpoint: {args_cli.checkpoint}")
        runner.agent.load(args_cli.checkpoint)

    print(f"[TensorBoard] tensorboard --logdir {log_root}")
    print(f"[TensorBoard] experiment dir : {runner.agent.experiment_dir}")

    runner.run()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
