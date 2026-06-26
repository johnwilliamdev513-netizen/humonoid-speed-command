"""Multi-clip AMP motion loader for the G1 locomotion task.

Supports a manifest of per-class NPZ clips with optional per-class sampling
weights and left/right mirror augmentation.  The NPZ schema matches the output
of ``scripts/csv_to_npz.py`` (the same schema consumed by the tracking task's
MotionCommand).

NPZ keys required per clip
--------------------------
Either the AMP locomotion schema::

    dof_names, body_names
    dof_positions, dof_velocities
    body_positions, body_rotations          # wxyz quaternions
    body_linear_velocities, body_angular_velocities
    fps

Or the tracking-task schema produced by ``scripts/csv_to_npz.py``::

    joint_pos, joint_vel
    body_pos_w, body_quat_w                 # wxyz quaternions
    body_lin_vel_w, body_ang_vel_w
    fps

When ``dof_names`` / ``body_names`` are absent, pass ``joint_names`` and
``body_names`` from the articulation to :class:`AmpMotionLoader`.
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Mirror joint mapping for the Unitree G1 (left <-> right).
# Joints NOT in this list are kept as-is (no sign flip, no index swap).
# The mapping is: left_joint_name -> right_joint_name pairs.
# Mirroring also flips the sign of hip-yaw, hip-roll, ankle-roll and
# all joints in the y-axis of the root, but the cleanest approach for
# a position-based generalized-coordinate representation is:
#   - swap left/right joint indices
#   - negate joints whose axis changes sign under a left<->right reflection
# ---------------------------------------------------------------------------

# G1 DOF pairs that are simply index-swapped (same sign after mirror).
_G1_SWAP_PAIRS: list[tuple[str, str]] = [
    ("left_hip_yaw_joint",        "right_hip_yaw_joint"),
    ("left_hip_roll_joint",       "right_hip_roll_joint"),
    ("left_hip_pitch_joint",      "right_hip_pitch_joint"),
    ("left_knee_joint",           "right_knee_joint"),
    ("left_ankle_pitch_joint",    "right_ankle_pitch_joint"),
    ("left_ankle_roll_joint",     "right_ankle_roll_joint"),
    ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint"),
    ("left_shoulder_roll_joint",  "right_shoulder_roll_joint"),
    ("left_shoulder_yaw_joint",   "right_shoulder_yaw_joint"),
    ("left_elbow_joint",          "right_elbow_joint"),
    ("left_wrist_roll_joint",     "right_wrist_roll_joint"),
    ("left_wrist_pitch_joint",    "right_wrist_pitch_joint"),
    ("left_wrist_yaw_joint",      "right_wrist_yaw_joint"),
]

# After swapping, these joints additionally need sign-negation because their
# joint axis points in the opposite direction after a sagittal-plane mirror.
# (hip_yaw, hip_roll, ankle_roll, shoulder_roll, shoulder_yaw, wrist_roll,
#  wrist_yaw, and the three waist joints around the y/z axes)
_G1_NEGATE_AFTER_SWAP: list[str] = [
    "left_hip_yaw_joint",    "right_hip_yaw_joint",
    "left_hip_roll_joint",   "right_hip_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_shoulder_yaw_joint",  "right_shoulder_yaw_joint",
    "left_wrist_roll_joint",    "right_wrist_roll_joint",
    "left_wrist_yaw_joint",     "right_wrist_yaw_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
]

# Body pairs to swap when mirroring body arrays.
_G1_BODY_SWAP_PAIRS: list[tuple[str, str]] = [
    ("left_hip_roll_link",       "right_hip_roll_link"),
    ("left_knee_link",           "right_knee_link"),
    ("left_ankle_roll_link",     "right_ankle_roll_link"),
    ("left_shoulder_roll_link",  "right_shoulder_roll_link"),
    ("left_elbow_link",          "right_elbow_link"),
    ("left_wrist_yaw_link",      "right_wrist_yaw_link"),
]


def _as_str_list(values) -> list[str]:
    return [str(v) for v in np.asarray(values).tolist()]


def _parse_npz_clip(
    data: np.lib.npyio.NpzFile,
    *,
    default_dof_names: Sequence[str] | None = None,
    default_body_names: Sequence[str] | None = None,
) -> dict:
    """Normalize tracking-task and AMP locomotion NPZ schemas."""
    files = set(data.files)

    if "dof_positions" in files:
        dof_positions = data["dof_positions"]
        dof_velocities = data["dof_velocities"]
        body_positions = data["body_positions"]
        body_rotations = data["body_rotations"]
        body_linear_velocities = data["body_linear_velocities"]
        body_angular_velocities = data["body_angular_velocities"]
    elif "joint_pos" in files:
        dof_positions = data["joint_pos"]
        dof_velocities = data["joint_vel"]
        body_positions = data["body_pos_w"]
        body_rotations = data["body_quat_w"]
        body_linear_velocities = data["body_lin_vel_w"]
        body_angular_velocities = data["body_ang_vel_w"]
    else:
        raise KeyError(
            "NPZ file does not contain a recognized motion schema. "
            "Expected AMP keys (dof_positions, ...) or tracking keys (joint_pos, ...)."
        )

    if "fps" not in files:
        raise KeyError("NPZ file is missing required key 'fps'.")

    if "dof_names" in files:
        dof_names = _as_str_list(data["dof_names"])
    elif default_dof_names is not None:
        dof_names = list(default_dof_names)
    else:
        raise KeyError(
            "NPZ file is missing 'dof_names'. Re-export with scripts/csv_to_npz.py "
            "or pass joint_names to AmpMotionLoader."
        )

    if "body_names" in files:
        body_names = _as_str_list(data["body_names"])
    elif default_body_names is not None:
        body_names = list(default_body_names)
    else:
        raise KeyError(
            "NPZ file is missing 'body_names'. Re-export with scripts/csv_to_npz.py "
            "or pass body_names to AmpMotionLoader."
        )

    if dof_positions.shape[1] != len(dof_names):
        raise ValueError(
            f"DOF count mismatch in NPZ: {dof_positions.shape[1]} frames vs {len(dof_names)} names."
        )
    if body_positions.shape[1] != len(body_names):
        raise ValueError(
            f"Body count mismatch in NPZ: {body_positions.shape[1]} bodies vs {len(body_names)} names."
        )

    return {
        "dof_names": dof_names,
        "body_names": body_names,
        "dof_positions": dof_positions,
        "dof_velocities": dof_velocities,
        "body_positions": body_positions,
        "body_rotations": body_rotations,
        "body_linear_velocities": body_linear_velocities,
        "body_angular_velocities": body_angular_velocities,
        "fps": float(np.asarray(data["fps"]).flat[0]),
    }


class _SingleClip:
    """Wraps one NPZ clip, handling interpolation internals."""

    def __init__(
        self,
        path: str,
        device: torch.device,
        *,
        default_dof_names: Sequence[str] | None = None,
        default_body_names: Sequence[str] | None = None,
    ) -> None:
        assert os.path.isfile(path), f"Motion clip not found: {path}"
        with np.load(path) as data:
            parsed = _parse_npz_clip(
                data,
                default_dof_names=default_dof_names,
                default_body_names=default_body_names,
            )

        self.device = device
        self._dof_names: list[str] = parsed["dof_names"]
        self._body_names: list[str] = parsed["body_names"]

        self.dof_positions = torch.tensor(parsed["dof_positions"], dtype=torch.float32, device=device)
        self.dof_velocities = torch.tensor(parsed["dof_velocities"], dtype=torch.float32, device=device)
        self.body_positions = torch.tensor(parsed["body_positions"], dtype=torch.float32, device=device)
        self.body_rotations = torch.tensor(parsed["body_rotations"], dtype=torch.float32, device=device)
        self.body_linear_velocities = torch.tensor(
            parsed["body_linear_velocities"], dtype=torch.float32, device=device
        )
        self.body_angular_velocities = torch.tensor(
            parsed["body_angular_velocities"], dtype=torch.float32, device=device
        )

        self.dt = 1.0 / parsed["fps"]
        self.num_frames: int = self.dof_positions.shape[0]
        self.duration: float = self.dt * (self.num_frames - 1)
        print(f"[AmpMotionLoader] Loaded '{os.path.basename(path)}': {self.num_frames} frames, {self.duration:.2f}s")

    # ------------------------------------------------------------------
    # Indexing helpers
    # ------------------------------------------------------------------

    @property
    def dof_names(self) -> list[str]:
        return self._dof_names

    @property
    def body_names(self) -> list[str]:
        return self._body_names

    def get_dof_index(self, names: list[str]) -> list[int]:
        out = []
        for n in names:
            assert n in self._dof_names, f"DOF '{n}' not in clip. Available: {self._dof_names}"
            out.append(self._dof_names.index(n))
        return out

    def get_body_index(self, names: list[str]) -> list[int]:
        out = []
        for n in names:
            assert n in self._body_names, f"Body '{n}' not in clip. Available: {self._body_names}"
            out.append(self._body_names.index(n))
        return out

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample_times(self, n: int) -> np.ndarray:
        return self.duration * np.random.uniform(0.0, 1.0, size=n)

    def _frame_blend(self, times: np.ndarray):
        phase = np.clip(times / self.duration, 0.0, 1.0)
        idx0 = (phase * (self.num_frames - 1)).round().astype(int)
        idx1 = np.minimum(idx0 + 1, self.num_frames - 1)
        blend = np.clip((times - idx0 * self.dt) / self.dt, 0.0, 1.0)
        return idx0, idx1, blend

    @staticmethod
    def _lerp(a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        while blend.ndim < a.ndim:
            blend = blend.unsqueeze(-1)
        return (1.0 - blend) * a + blend * b

    @staticmethod
    def _slerp(q0: torch.Tensor, q1: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        while blend.ndim < q0.ndim:
            blend = blend.unsqueeze(-1)
        cos_ht = (q0 * q1).sum(dim=-1, keepdim=True)
        neg = (cos_ht < 0).squeeze(-1)
        q1 = q1.clone()
        q1[neg] = -q1[neg]
        cos_ht = torch.abs(cos_ht)
        ht = torch.acos(cos_ht.clamp(-1.0, 1.0))
        sin_ht = torch.sqrt((1.0 - cos_ht * cos_ht).clamp(min=0.0))
        ra = torch.where(sin_ht < 1e-3, 1.0 - blend, torch.sin((1.0 - blend) * ht) / (sin_ht + 1e-8))
        rb = torch.where(sin_ht < 1e-3, blend,        torch.sin(blend * ht)        / (sin_ht + 1e-8))
        return ra * q0 + rb * q1

    def sample(self, times: np.ndarray):
        idx0, idx1, blend_np = self._frame_blend(times)
        blend = torch.tensor(blend_np, dtype=torch.float32, device=self.device)
        lerp = self._lerp
        return (
            lerp(self.dof_positions[idx0], self.dof_positions[idx1], blend),
            lerp(self.dof_velocities[idx0], self.dof_velocities[idx1], blend),
            lerp(self.body_positions[idx0], self.body_positions[idx1], blend),
            self._slerp(self.body_rotations[idx0], self.body_rotations[idx1], blend),
            lerp(self.body_linear_velocities[idx0], self.body_linear_velocities[idx1], blend),
            lerp(self.body_angular_velocities[idx0], self.body_angular_velocities[idx1], blend),
        )


# ---------------------------------------------------------------------------
# Public multi-clip loader
# ---------------------------------------------------------------------------

class AmpMotionLoader:
    """Multi-clip motion loader for AMP.

    Loads a manifest of NPZ clips (list of file paths, or a path to a JSON
    manifest).  Sampling is proportional to clip duration (weighted by
    ``weights`` if provided) so longer/higher-priority clips are drawn more
    often.  Mirror augmentation doubles the dataset by reflecting each clip
    across the sagittal plane.

    Args:
        manifest:        List of .npz file paths, OR path to a JSON file whose
                         ``clips`` key is a list of ``{path, weight}`` objects.
        device:          Torch device.
        mirror:          If True, add mirrored versions of every clip.
        weights:         Optional per-clip weights (same order as *manifest*).
                         Overridden by JSON manifest weights when present.
        joint_names:     Fallback DOF names when clips omit ``dof_names``.
        body_names:      Fallback body names when clips omit ``body_names``.
    """

    def __init__(
        self,
        manifest: list[str] | str,
        device: torch.device,
        *,
        mirror: bool = True,
        weights: list[float] | None = None,
        joint_names: Sequence[str] | None = None,
        body_names: Sequence[str] | None = None,
    ) -> None:
        self.device = device
        self.mirror = mirror

        paths, json_weights = self._resolve_manifest(manifest)
        if weights is None:
            weights = json_weights

        self._clips: list[_SingleClip] = []
        self._is_mirrored: list[bool] = []
        self._raw_weights: list[float] = []

        for i, p in enumerate(paths):
            clip = _SingleClip(
                p,
                device,
                default_dof_names=joint_names,
                default_body_names=body_names,
            )
            w = weights[i] if weights and i < len(weights) else 1.0
            self._clips.append(clip)
            self._is_mirrored.append(False)
            self._raw_weights.append(w * clip.duration)
            if mirror:
                self._clips.append(clip)
                self._is_mirrored.append(True)
                self._raw_weights.append(w * clip.duration)

        total = sum(self._raw_weights)
        self._probs = np.array(self._raw_weights, dtype=np.float64) / total

        # Use the first real (non-mirrored) clip to resolve DOF/body names.
        self._ref_clip = self._clips[0]

        # Build mirror permutation arrays once.
        self._dof_mirror_idx: np.ndarray | None = None
        self._dof_mirror_signs: np.ndarray | None = None
        self._body_mirror_idx: np.ndarray | None = None
        if mirror:
            self._build_mirror_maps()

    # ------------------------------------------------------------------
    # Properties forwarded from the reference clip
    # ------------------------------------------------------------------

    @property
    def dof_names(self) -> list[str]:
        return self._ref_clip.dof_names

    @property
    def body_names(self) -> list[str]:
        return self._ref_clip.body_names

    @property
    def dt(self) -> float:
        return self._ref_clip.dt

    def get_dof_index(self, names: list[str]) -> list[int]:
        return self._ref_clip.get_dof_index(names)

    def get_body_index(self, names: list[str]) -> list[int]:
        return self._ref_clip.get_body_index(names)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample_times(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample *n* (clip_index, time) pairs proportional to clip weights.

        Returns:
            clip_indices: (n,) int array
            times:        (n,) float array
        """
        clip_indices = np.random.choice(len(self._clips), size=n, p=self._probs)
        times = np.array([self._clips[i].sample_times(1)[0] for i in clip_indices])
        return clip_indices, times

    def sample(
        self, num_samples: int, clip_indices: np.ndarray | None = None, times: np.ndarray | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample *num_samples* motion frames.

        Returns 6-tuple: dof_pos, dof_vel, body_pos, body_rot (wxyz), body_lin_vel, body_ang_vel.
        Each tensor has shape (N, ...) aligned to the reference-clip DOF/body ordering.
        """
        if clip_indices is None or times is None:
            clip_indices, times = self.sample_times(num_samples)

        # Group by clip to batch-sample efficiently.
        unique_clips = np.unique(clip_indices)
        dof_pos_list = [None] * num_samples
        dof_vel_list = [None] * num_samples
        body_pos_list = [None] * num_samples
        body_rot_list = [None] * num_samples
        body_lv_list  = [None] * num_samples
        body_av_list  = [None] * num_samples

        for ci in unique_clips:
            mask = clip_indices == ci
            idxs = np.where(mask)[0]
            t_batch = times[idxs]
            (dp, dv, bp, br, blv, bav) = self._clips[ci].sample(t_batch)
            if self._is_mirrored[ci]:
                dp, dv, bp, br, blv, bav = self._apply_mirror(dp, dv, bp, br, blv, bav)
            for local_i, global_i in enumerate(idxs):
                dof_pos_list[global_i] = dp[local_i]
                dof_vel_list[global_i] = dv[local_i]
                body_pos_list[global_i] = bp[local_i]
                body_rot_list[global_i] = br[local_i]
                body_lv_list[global_i]  = blv[local_i]
                body_av_list[global_i]  = bav[local_i]

        return (
            torch.stack(dof_pos_list),
            torch.stack(dof_vel_list),
            torch.stack(body_pos_list),
            torch.stack(body_rot_list),
            torch.stack(body_lv_list),
            torch.stack(body_av_list),
        )

    # ------------------------------------------------------------------
    # Mirror helpers
    # ------------------------------------------------------------------

    def _build_mirror_maps(self) -> None:
        dof_names = self._ref_clip.dof_names
        n_dof = len(dof_names)
        idx = list(range(n_dof))
        signs = [1.0] * n_dof
        name2i = {n: i for i, n in enumerate(dof_names)}

        for l_name, r_name in _G1_SWAP_PAIRS:
            if l_name in name2i and r_name in name2i:
                li, ri = name2i[l_name], name2i[r_name]
                idx[li], idx[ri] = ri, li

        for jname in _G1_NEGATE_AFTER_SWAP:
            if jname in name2i:
                signs[name2i[jname]] = -1.0

        self._dof_mirror_idx = np.array(idx, dtype=np.int64)
        self._dof_mirror_signs = torch.tensor(signs, dtype=torch.float32, device=self.device)

        body_names = self._ref_clip.body_names
        n_body = len(body_names)
        body_idx = list(range(n_body))
        bname2i = {n: i for i, n in enumerate(body_names)}
        for l_name, r_name in _G1_BODY_SWAP_PAIRS:
            if l_name in bname2i and r_name in bname2i:
                li, ri = bname2i[l_name], bname2i[r_name]
                body_idx[li], body_idx[ri] = ri, li
        self._body_mirror_idx = np.array(body_idx, dtype=np.int64)

    def _apply_mirror(
        self,
        dof_pos: torch.Tensor,
        dof_vel: torch.Tensor,
        body_pos: torch.Tensor,
        body_rot: torch.Tensor,
        body_lv: torch.Tensor,
        body_av: torch.Tensor,
    ):
        """Reflect a batch of motion frames across the sagittal (XZ) plane."""
        if self._dof_mirror_idx is None:
            return dof_pos, dof_vel, body_pos, body_rot, body_lv, body_av

        di = self._dof_mirror_idx
        bi = self._body_mirror_idx
        s  = self._dof_mirror_signs

        dof_pos_m = dof_pos[:, di] * s
        dof_vel_m = dof_vel[:, di] * s

        body_pos_m = body_pos[:, bi].clone()
        body_pos_m[..., 1] *= -1.0  # negate Y

        body_rot_m = body_rot[:, bi].clone()
        # Negate qx and qz to reflect around XZ plane (flip roll/yaw).
        body_rot_m[..., 1] *= -1.0  # qx
        body_rot_m[..., 3] *= -1.0  # qz

        body_lv_m = body_lv[:, bi].clone()
        body_lv_m[..., 1] *= -1.0

        body_av_m = body_av[:, bi].clone()
        body_av_m[..., 0] *= -1.0  # negate wx
        body_av_m[..., 2] *= -1.0  # negate wz

        return dof_pos_m, dof_vel_m, body_pos_m, body_rot_m, body_lv_m, body_av_m

    # ------------------------------------------------------------------
    # Manifest loading
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_manifest(manifest: list[str] | str) -> tuple[list[str], list[float] | None]:
        """Return (paths, weights).  Weights may be None if uniform."""
        if isinstance(manifest, str) and manifest.endswith(".json"):
            import json
            with open(manifest) as f:
                data = json.load(f)
            entries = data.get("clips", data)
            if isinstance(entries, list) and entries and isinstance(entries[0], dict):
                paths   = [e["path"] for e in entries]
                weights = [float(e.get("weight", 1.0)) for e in entries]
            else:
                paths   = [str(e) for e in entries]
                weights = None
            return paths, weights
        elif isinstance(manifest, list):
            return manifest, None
        else:
            raise ValueError(f"manifest must be a list of paths or a .json file path, got: {manifest!r}")
