"""Shared CLI helpers for the whole_body_tracking skrl scripts."""

from __future__ import annotations

import argparse
import json
import pathlib


def add_skrl_amp_args(parser: argparse.ArgumentParser) -> None:
    """Add skrl + AMP-specific arguments to an argument parser."""
    g = parser.add_argument_group("skrl_amp", description="skrl AMP arguments")

    g.add_argument("--seed", type=int, default=None, help="Random seed.")
    g.add_argument("--max_iterations", type=int, default=None, help="Override total training timesteps.")
    g.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Checkpoint .pt file, a run directory, or a checkpoints/ directory. "
            "When omitted, the latest agent_*.pt under logs/skrl/<experiment>/ is used."
        ),
    )
    g.add_argument(
        "--load_run",
        type=str,
        default=None,
        help="Run subdirectory (regex) under logs/skrl/<experiment>/ when auto-selecting a checkpoint.",
    )
    g.add_argument(
        "--motion_manifest",
        type=str,
        nargs="+",
        default=None,
        help=(
            "One or more .npz clip paths, a directory of .npz files, or a single .json manifest. "
            "Required for training; optional for play (omit to use random velocity commands)."
        ),
    )
    g.add_argument(
        "--tracking_checkpoint",
        type=str,
        default=None,
        help=(
            "Path to the pre-trained rsl_rl tracking policy .pt file (frozen low-level controller). "
            "When omitted, the value from env_cfg.tracking_checkpoint is used "
            "(default: policy/tracking/walk_run_sprint.pt relative to the working directory)."
        ),
    )


def resolve_motion_manifest(raw: list[str] | None) -> list[str] | str | None:
    """Expand CLI motion_manifest entries into a clean list of .npz paths or a .json path.

    Accepts:
    - A single .json file -> returned as-is (the loader handles it).
    - One or more .npz files or directories -> returns a flat list of .npz paths.
    """
    if raw is None:
        return None

    # Single JSON manifest: pass straight through.
    if len(raw) == 1 and raw[0].endswith(".json"):
        p = pathlib.Path(raw[0]).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Motion manifest not found: {p}")
        return str(p)

    # Otherwise: expand files and directories into a flat .npz list.
    resolved: list[str] = []
    seen: set[str] = set()
    for entry in raw:
        p = pathlib.Path(entry).resolve()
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
        elif p.is_file() and p.suffix == ".npz":
            key = str(p)
            if key not in seen:
                seen.add(key)
                resolved.append(key)
        elif p.is_file():
            raise ValueError(f"Expected a .npz file or directory, got: {p}")
        else:
            raise FileNotFoundError(f"Motion path not found: {p}")
    return resolved


def _latest_agent_checkpoint_in_dir(directory: pathlib.Path) -> str:
    """Return the latest ``agent_*.pt`` under *directory* or ``directory/checkpoints``."""
    search_dir = directory
    if (directory / "checkpoints").is_dir():
        search_dir = directory / "checkpoints"
    candidates = sorted(search_dir.glob("agent_*.pt"), key=lambda p: p.name)
    if not candidates:
        raise FileNotFoundError(f"No agent_*.pt checkpoints found under: {search_dir}")
    return str(candidates[-1].resolve())


def load_motion_manifest_from_env_yaml(env_yaml: str | pathlib.Path) -> list[str] | str | None:
    """Extract ``motion_manifest`` from a training ``params/env.yaml`` without full parsing.

    Isaac Lab's ``dump_yaml`` can embed Python-specific tags (e.g. ``builtins.slice``)
    that break ``yaml.full_load``.  This scans only the ``motion_manifest`` block.
    """
    path = pathlib.Path(env_yaml)
    if not path.is_file():
        return None

    manifest_paths: list[str] = []
    in_manifest = False

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("motion_manifest:"):
            in_manifest = True
            inline = line.split(":", 1)[1].strip()
            if inline:
                return inline.strip("'\"")
            continue

        if not in_manifest:
            continue

        stripped = line.strip()
        if stripped.startswith("- "):
            manifest_paths.append(stripped[2:].strip().strip("'\""))
        elif stripped == "":
            continue
        else:
            # Next root-level key — stop collecting.
            break

    return manifest_paths if manifest_paths else None


def resolve_motion_manifest_from_checkpoint(checkpoint_path: str) -> list[str] | str | None:
    """Recover motion manifest from ``params/env.yaml`` next to a skrl checkpoint."""
    env_yaml = pathlib.Path(checkpoint_path).parent.parent / "params" / "env.yaml"
    return load_motion_manifest_from_env_yaml(env_yaml)


def resolve_checkpoint_path(
    checkpoint: str | None,
    *,
    log_root: str,
    load_run: str | None = None,
) -> str:
    """Resolve a skrl AMP checkpoint for play / resume.

    Resolution order:
    1. ``checkpoint`` is an existing ``.pt`` file → use as-is.
    2. ``checkpoint`` is a directory → latest ``agent_*.pt`` inside (or in ``checkpoints/``).
    3. Otherwise → latest ``agent_*.pt`` under ``log_root/<run>/checkpoints/``,
       optionally filtered by ``load_run`` (regex on run folder name).
    """
    if checkpoint is not None:
        p = pathlib.Path(checkpoint).resolve()
        if p.is_file():
            return str(p)
        if p.is_dir():
            return _latest_agent_checkpoint_in_dir(p)
        raise FileNotFoundError(f"Checkpoint path not found: {p}")

    from isaaclab_tasks.utils import get_checkpoint_path

    run_dir = load_run if load_run else ".*"
    return get_checkpoint_path(
        log_root,
        run_dir=run_dir,
        other_dirs=["checkpoints"],
        checkpoint=r"agent_.*\.pt",
    )
