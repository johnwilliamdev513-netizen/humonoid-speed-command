from __future__ import annotations

import argparse
import pathlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg


def resolve_motion_paths(raw_paths: list[str]) -> list[str]:
    """Expand a mixed list of NPZ file paths and/or directories into a flat list of NPZ paths.

    Each entry in *raw_paths* may be:
    - a path to a single ``.npz`` file, or
    - a path to a directory — every ``*.npz`` file inside it is included (sorted).

    Returns an ordered list of absolute path strings with duplicates removed.
    Raises :class:`FileNotFoundError` if an entry is neither an existing file nor an
    existing directory, and :class:`ValueError` if a directory contains no NPZ files.
    """
    resolved: list[str] = []
    seen: set[str] = set()

    for raw in raw_paths:
        p = pathlib.Path(raw).resolve()
        if p.is_dir():
            npz_files = sorted(p.rglob("*.npz"))
            if not npz_files:
                raise ValueError(
                    f"No .npz files found in directory (searched recursively): {p}"
                )
            for f in npz_files:
                key = str(f)
                if key not in seen:
                    seen.add(key)
                    resolved.append(key)
        elif p.is_file():
            key = str(p)
            if key not in seen:
                seen.add(key)
                resolved.append(key)
        else:
            raise FileNotFoundError(f"Motion path not found: {p}")

    return resolved


def add_rsl_rl_args(parser: argparse.ArgumentParser):
    """Add RSL-RL arguments to the parser."""
    arg_group = parser.add_argument_group("rsl_rl", description="Arguments for RSL-RL agent.")
    # -- experiment arguments
    arg_group.add_argument(
        "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
    )
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
    # -- load arguments
    arg_group.add_argument("--resume", type=bool, default=None, help="Whether to resume from a checkpoint.")
    arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
    # -- logger arguments
    arg_group.add_argument(
        "--logger",
        type=str,
        default=None,
        choices={"tensorboard", "neptune"},
        help="Logger module to use.",
    )
    arg_group.add_argument(
        "--log_project_name",
        type=str,
        default=None,
        help="Name of the logging project when using neptune.",
    )


def parse_rsl_rl_cfg(task_name: str, args_cli: argparse.Namespace) -> RslRlOnPolicyRunnerCfg:
    """Parse configuration for RSL-RL agent based on inputs."""
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    rslrl_cfg: RslRlOnPolicyRunnerCfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")
    rslrl_cfg = update_rsl_rl_cfg(rslrl_cfg, args_cli)
    return rslrl_cfg


def update_rsl_rl_cfg(agent_cfg: RslRlOnPolicyRunnerCfg, args_cli: argparse.Namespace):
    """Update configuration for RSL-RL agent based on inputs."""
    if hasattr(args_cli, "seed") and args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.resume is not None:
        agent_cfg.resume = args_cli.resume
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger
    if agent_cfg.logger == "neptune" and args_cli.log_project_name:
        agent_cfg.neptune_project = args_cli.log_project_name

    return agent_cfg
