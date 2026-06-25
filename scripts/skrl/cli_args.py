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
        "--checkpoint", type=str, default=None, help="Path to a checkpoint to resume from or evaluate."
    )
    g.add_argument(
        "--motion_manifest",
        type=str,
        nargs="+",
        default=None,
        help=(
            "One or more .npz clip paths, a directory of .npz files, or a single .json manifest. "
            "Required for the AMP locomotion task."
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
            npz_files = sorted(p.glob("*.npz"))
            if not npz_files:
                raise ValueError(f"No .npz files found in directory: {p}")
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
