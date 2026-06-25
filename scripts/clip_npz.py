"""Clip and filter motion data stored in NPZ files.

Supports the tracking-task schema (``joint_pos``, ``body_lin_vel_w``, …) produced
by ``csv_to_npz.py`` and the AMP locomotion schema (``dof_positions``,
``body_linear_velocities``, …).

After time and/or speed filtering, each contiguous frame run is saved as its
own NPZ file. Segments with a duration of 2 seconds or less are skipped.

.. code-block:: bash

    # Extract a time window (seconds, end inclusive)
    python clip_npz.py --input_file motion.npz --output_file motion_clip.npz \\
        --start_time 1.0 --end_time 5.0

    # Keep only frames whose root horizontal speed is in [1.0, 3.0] m/s
    python clip_npz.py --input_file motion.npz --output_file motion_run.npz \\
        --min_speed 1.0 --max_speed 3.0

    # Speed filtering may produce multiple clips: motion_run_000.npz, motion_run_001.npz, ...
    python clip_npz.py --input_file motion.npz --output_file motion_run.npz \\
        --start_time 0.5 --end_time 10.0 --min_speed 2.0
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


MIN_CLIP_DURATION_S = 2.0

TIME_SERIES_KEYS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "dof_positions",
    "dof_velocities",
    "body_positions",
    "body_rotations",
    "body_linear_velocities",
    "body_angular_velocities",
)

BODY_LIN_VEL_KEYS = ("body_lin_vel_w", "body_linear_velocities")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clip an NPZ motion file by time and/or root horizontal speed.",
    )
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input .npz file.")
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help=(
            "Path for the output .npz file. When multiple contiguous clips remain, "
            "files are written as '<stem>_000.npz', '<stem>_001.npz', ... in the same directory."
        ),
    )
    parser.add_argument(
        "--start_time",
        type=float,
        default=0.0,
        help="Start time in seconds (default: 0.0).",
    )
    parser.add_argument(
        "--end_time",
        type=float,
        default=None,
        help="End time in seconds, inclusive (default: full clip duration).",
    )
    parser.add_argument(
        "--min_speed",
        type=float,
        default=None,
        help="Minimum root horizontal speed in m/s. Frames below this are removed.",
    )
    parser.add_argument(
        "--max_speed",
        type=float,
        default=None,
        help="Maximum root horizontal speed in m/s. Frames above this are removed.",
    )
    parser.add_argument(
        "--root_body_index",
        type=int,
        default=0,
        help="Body index used for speed filtering (default: 0, the root).",
    )
    return parser.parse_args()


def _fps(data: np.lib.npyio.NpzFile) -> float:
    if "fps" not in data.files:
        raise KeyError("NPZ file is missing required key 'fps'.")
    return float(np.asarray(data["fps"]).flat[0])


def _num_frames(data: np.lib.npyio.NpzFile) -> int:
    for key in TIME_SERIES_KEYS:
        if key in data.files:
            return int(data[key].shape[0])
    raise KeyError(
        "NPZ file does not contain a recognized time-series array. "
        f"Expected one of: {', '.join(TIME_SERIES_KEYS)}"
    )


def _body_lin_vel(data: np.lib.npyio.NpzFile) -> np.ndarray:
    for key in BODY_LIN_VEL_KEYS:
        if key in data.files:
            return np.asarray(data[key])
    raise KeyError(
        "Speed filtering requires body linear velocity data. "
        f"Expected one of: {', '.join(BODY_LIN_VEL_KEYS)}"
    )


def _time_window_mask(num_frames: int, fps: float, start_time: float, end_time: float) -> np.ndarray:
    duration = (num_frames - 1) / fps if num_frames > 0 else 0.0
    if start_time < 0.0:
        raise ValueError(f"--start_time must be >= 0, got {start_time}.")
    if end_time < start_time:
        raise ValueError(f"--end_time ({end_time}) must be >= --start_time ({start_time}).")
    if start_time > duration:
        raise ValueError(
            f"--start_time ({start_time:.3f}s) exceeds clip duration ({duration:.3f}s)."
        )

    start_frame = int(round(start_time * fps))
    end_frame = int(round(end_time * fps))
    start_frame = max(0, min(start_frame, num_frames))
    end_frame = max(start_frame, min(end_frame, num_frames - 1))

    mask = np.zeros(num_frames, dtype=bool)
    mask[start_frame : end_frame + 1] = True
    return mask


def _speed_mask(
    data: np.lib.npyio.NpzFile,
    min_speed: float | None,
    max_speed: float | None,
    root_body_index: int,
) -> np.ndarray:
    if min_speed is None and max_speed is None:
        num_frames = _num_frames(data)
        return np.ones(num_frames, dtype=bool)

    if min_speed is not None and max_speed is not None and min_speed > max_speed:
        raise ValueError(f"--min_speed ({min_speed}) must be <= --max_speed ({max_speed}).")

    body_lin_vel = _body_lin_vel(data)
    if root_body_index < 0 or root_body_index >= body_lin_vel.shape[1]:
        raise ValueError(
            f"--root_body_index {root_body_index} is out of range for {body_lin_vel.shape[1]} bodies."
        )

    root_vel = body_lin_vel[:, root_body_index, :]
    horizontal_speed = np.linalg.norm(root_vel[:, :2], axis=-1)

    mask = np.ones(body_lin_vel.shape[0], dtype=bool)
    if min_speed is not None:
        mask &= horizontal_speed >= min_speed
    if max_speed is not None:
        mask &= horizontal_speed <= max_speed
    return mask


def _contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive (start_frame, end_frame) pairs for each True run in *mask*."""
    segments: list[tuple[int, int]] = []
    start: int | None = None

    for index, selected in enumerate(mask):
        if selected and start is None:
            start = index
        elif not selected and start is not None:
            segments.append((start, index - 1))
            start = None

    if start is not None:
        segments.append((start, len(mask) - 1))
    return segments


def _segment_duration(start_frame: int, end_frame: int, fps: float) -> float:
    num_frames = end_frame - start_frame + 1
    if num_frames <= 1:
        return 0.0
    return (num_frames - 1) / fps


def _apply_range(data: np.lib.npyio.NpzFile, start_frame: int, end_frame: int) -> dict[str, np.ndarray]:
    num_frames = _num_frames(data)
    frame_slice = slice(start_frame, end_frame + 1)

    output: dict[str, np.ndarray] = {}
    for key in data.files:
        arr = np.asarray(data[key])
        if arr.ndim >= 1 and arr.shape[0] == num_frames:
            output[key] = arr[frame_slice]
        else:
            output[key] = arr
    return output


def _output_paths(output_file: str, count: int) -> list[str]:
    if count == 1:
        return [output_file]

    directory = os.path.dirname(os.path.abspath(output_file))
    stem, ext = os.path.splitext(os.path.basename(output_file))
    if not ext:
        ext = ".npz"
    return [os.path.join(directory, f"{stem}_{index:03d}{ext}") for index in range(count)]


def clip_npz(
    input_file: str,
    output_file: str,
    start_time: float = 0.0,
    end_time: float | None = None,
    min_speed: float | None = None,
    max_speed: float | None = None,
    root_body_index: int = 0,
) -> list[str]:
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    with np.load(input_file) as data:
        fps = _fps(data)
        num_frames = _num_frames(data)
        duration = (num_frames - 1) / fps if num_frames > 0 else 0.0
        resolved_end_time = duration if end_time is None else end_time

        time_mask = _time_window_mask(num_frames, fps, start_time, resolved_end_time)
        speed_mask = _speed_mask(data, min_speed, max_speed, root_body_index)
        combined_mask = time_mask & speed_mask

        if not combined_mask.any():
            raise ValueError("No frames remain after clipping/filtering.")

        segments = _contiguous_segments(combined_mask)
        valid_segments = [
            segment
            for segment in segments
            if _segment_duration(segment[0], segment[1], fps) > MIN_CLIP_DURATION_S
        ]
        skipped = len(segments) - len(valid_segments)

        if not valid_segments:
            raise ValueError(
                f"No clips longer than {MIN_CLIP_DURATION_S:.1f}s remain after clipping/filtering."
            )

        output_paths = _output_paths(output_file, len(valid_segments))
        saved_paths: list[str] = []

        print(f"[INFO]: Input:  {num_frames} frames, {duration:.3f}s @ {fps:g} fps")
        print(
            f"[INFO]: Filter: time [{start_time:.3f}, {resolved_end_time:.3f}] s"
            + (
                f", speed [{min_speed}, {max_speed}] m/s"
                if min_speed is not None or max_speed is not None
                else ""
            )
        )
        if skipped:
            print(f"[INFO]: Skipped {skipped} clip(s) with duration <= {MIN_CLIP_DURATION_S:.1f}s")

        for clip_index, (segment, path) in enumerate(zip(valid_segments, output_paths)):
            start_frame, end_frame = segment
            output = _apply_range(data, start_frame, end_frame)
            out_frames = end_frame - start_frame + 1
            out_duration = _segment_duration(start_frame, end_frame, fps)

            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
            np.savez(path, **output)
            saved_paths.append(path)
            print(
                f"[INFO]: Clip {clip_index}: frames [{start_frame}, {end_frame}], "
                f"{out_frames} frames, {out_duration:.3f}s -> {path}"
            )

    return saved_paths


def main() -> None:
    args = parse_args()
    try:
        clip_npz(
            input_file=args.input_file,
            output_file=args.output_file,
            start_time=args.start_time,
            end_time=args.end_time,
            min_speed=args.min_speed,
            max_speed=args.max_speed,
            root_body_index=args.root_body_index,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"[ERROR]: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
