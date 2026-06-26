"""AMP-augmented ManagerBasedRLEnv for the G1 velocity-locomotion task.

Hierarchical design
-------------------
``LocomotionAmpEnv`` wraps a *frozen* rsl_rl tracking policy (the low level)
and trains a *high-level* skrl AMP actor (the high level) that translates
velocity commands ``(vx, vy, ω_z)`` into a per-step reference frame consumed
by the frozen tracker.

High-level actor (64-dim output)
  [0:3]   anchor position offset in the robot-anchor frame (scaled meters)
  [3:6]   anchor orientation as axis-angle → expanded to 6D rotation inside env
  [6:35]  joint-position residual → ref_joint_pos = default + scale * action
  [35:64] reference joint velocities (scaled rad/s)

These are decoded into a 160-dim tracker observation:
  ref_joint_pos(29) + ref_joint_vel(29) + anchor_pos_b(3) + anchor_ori_6d(6)
  + base_lin_vel(3) + base_ang_vel(3) + joint_pos_rel(29) + joint_vel(29)
  + last_tracker_action(29)

The frozen tracker outputs 29 joint targets that drive the physics.
The task rewards and AMP discriminator score the *resulting robot motion*,
not the raw high-level action.

AMP plumbing (unchanged from the flat design)
---------------------------------------------
* ``amp_observation_space``  – gymnasium.spaces.Box advertised on the env.
* ``amp_observation_buffer`` – rolling (num_envs, H, amp_obs_per_frame) buffer.
* ``collect_reference_motions()`` – samples (N, H*amp_obs_per_frame) tensors.
* ``step()`` override – attaches ``info["amp_obs"]`` after every env step.
* Optional Reference State Init (RSI) – fraction of resets start from clip frames.

Conditional discriminator (context velocity)
--------------------------------------------
Each per-frame AMP observation is augmented with a 3-dim velocity context
``(vx, vy, ω_z)``.  For on-policy transitions the context is the *commanded*
velocity; for reference transitions it is the *clip's own pelvis velocity*.
"""

from __future__ import annotations

import os

import gymnasium as gym
import numpy as np
import torch

from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply

from whole_body_tracking.tasks.locomotion.frozen_tracker import FrozenTracker
from whole_body_tracking.tasks.locomotion.mdp.motion_loader import AmpMotionLoader


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_motion_manifest(manifest) -> bool:
    """Return True when a non-empty motion manifest is configured."""
    if manifest is None or manifest is MISSING:
        return False
    if isinstance(manifest, str):
        return bool(manifest.strip())
    return len(manifest) > 0


def _rotvec_to_6d(rotvec: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle ``(N, 3)`` to 6D rotation ``(N, 6)``.

    The layout MUST match exactly what the frozen tracker was trained on,
    namely ``matrix_from_quat(R)[..., :2].reshape(N, -1)`` in the tracking
    env's ``motion_anchor_ori_b``.  That slice keeps the first two columns
    of ``R`` (shape ``(N, 3, 2)``) and flattens row-major, giving the
    *interleaved* order::

        [R00, R01, R10, R11, R20, R21]

    (NOT the block order ``[col0, col1] = [R00, R10, R20, R01, R11, R21]``).
    Feeding the block order to the tracker permutes 4 of the 6 components
    and breaks the obs normalizer.  Near-zero rotations map to the identity
    ``[1, 0, 0, 1, 0, 0]``.
    """
    angle = rotvec.norm(dim=-1, keepdim=True)           # (N, 1)
    near_zero_mask = (angle.squeeze(-1) < 1e-7)         # (N,)

    safe_angle = angle.clamp(min=1e-7)
    axis = rotvec / safe_angle                          # (N, 3)

    c = torch.cos(safe_angle)                           # (N, 1)
    s = torch.sin(safe_angle)
    t = 1.0 - c

    x = axis[:, 0:1]
    y = axis[:, 1:2]
    z = axis[:, 2:3]

    # Rodrigues rotation-matrix entries (first two columns).
    r00 = t * x * x + c
    r10 = t * x * y + s * z
    r20 = t * x * z - s * y
    r01 = t * x * y - s * z
    r11 = t * y * y + c
    r21 = t * y * z + s * x

    # Interleaved layout to match matrix_from_quat(R)[..., :2].reshape(-1).
    rot6d = torch.cat([r00, r01, r10, r11, r20, r21], dim=-1)  # (N, 6)

    # Near-zero: identity → [R00, R01, R10, R11, R20, R21] = [1, 0, 0, 1, 0, 0].
    identity = rot6d.new_zeros(rot6d.shape)
    identity[:, 0] = 1.0
    identity[:, 3] = 1.0
    rot6d[near_zero_mask] = identity[near_zero_mask]

    return rot6d


# ---------------------------------------------------------------------------
# Per-frame AMP observation (86-dim for G1 with 4 key bodies)
# dof_pos(29) + dof_vel(29) + root_height(1) + root_tang_norm(6)
# + root_lin_vel(3) + root_ang_vel(3) + 4*key_body_pos_rel(12)
# + context_vel(3)  [vx, vy, ω_z — commanded or clip-own pelvis vel]  = 86
# ---------------------------------------------------------------------------

def _quat_to_tangent_and_normal(q: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternions to a 6-dim tangent+normal representation."""
    ref_tan = torch.zeros_like(q[..., :3])
    ref_nor = torch.zeros_like(q[..., :3])
    ref_tan[..., 0] = 1.0
    ref_nor[..., 2] = 1.0
    tan = quat_apply(q, ref_tan)
    nor = quat_apply(q, ref_nor)
    return torch.cat([tan, nor], dim=-1)


def _compute_amp_obs_frame(
    dof_pos: torch.Tensor,           # (N, 29)
    dof_vel: torch.Tensor,           # (N, 29)
    root_pos: torch.Tensor,          # (N, 3)
    root_quat: torch.Tensor,         # (N, 4) wxyz
    root_lin_vel: torch.Tensor,      # (N, 3)
    root_ang_vel: torch.Tensor,      # (N, 3)
    key_body_pos: torch.Tensor,      # (N, K, 3)
    context_vel: torch.Tensor,       # (N, 3)  [vx, vy, ω_z]
) -> torch.Tensor:                   # (N, 86)
    key_rel = (key_body_pos - root_pos.unsqueeze(1)).reshape(root_pos.shape[0], -1)
    return torch.cat(
        [
            dof_pos,
            dof_vel,
            root_pos[:, 2:3],
            _quat_to_tangent_and_normal(root_quat),
            root_lin_vel,
            root_ang_vel,
            key_rel,
            context_vel,
        ],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# Environment class
# ---------------------------------------------------------------------------

class LocomotionAmpEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv subclass exposing the hierarchical AMP interface for skrl.

    The high-level actor (trained) outputs a 64-dim reference frame.
    The frozen tracking policy (low level) receives the decoded 160-dim
    tracker observation and outputs 29 joint targets that actuate the robot.
    """

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        robot = self.scene["robot"]
        joint_names: list[str] = robot.data.joint_names
        body_names:  list[str] = robot.data.body_names

        # ------------------------------------------------------------------
        # Frozen tracking policy (low level)
        # ------------------------------------------------------------------
        tracking_ckpt: str = getattr(cfg, "tracking_checkpoint", "")
        if not os.path.isabs(tracking_ckpt):
            tracking_ckpt = os.path.abspath(tracking_ckpt)

        self._frozen_tracker = FrozenTracker(tracking_ckpt, self.device)
        self._num_tracker_actions: int = self._frozen_tracker.num_actions  # 29

        # Buffer for the tracker's last output (used in tracker obs next step).
        self._last_tracker_action = torch.zeros(
            (self.num_envs, self._num_tracker_actions), device=self.device
        )

        # Default joint positions used to center the joint-pos decode.
        # Shape: (1, 29) — same for all envs at startup.
        self._default_joint_pos = robot.data.default_joint_pos.clone()

        # Anchor body index for building the tracker obs (e.g. "torso_link").
        anchor_body: str = getattr(cfg, "tracker_anchor_body_name", "torso_link")
        self._tracker_anchor_body_idx: int = body_names.index(anchor_body)

        # Decode scales (from cfg, with sensible defaults)
        self._hl_anchor_pos_scale: float = getattr(cfg, "hl_anchor_pos_scale", 0.2)
        self._hl_anchor_rot_scale: float = getattr(cfg, "hl_anchor_rot_scale", 0.5)
        self._hl_joint_pos_scale: float  = getattr(cfg, "hl_joint_pos_scale",  0.5)
        self._hl_joint_vel_scale: float  = getattr(cfg, "hl_joint_vel_scale",  2.0)

        # ------------------------------------------------------------------
        # Override the action space to 64-dim (high-level) so skrl builds
        # a 64-dim policy.  The physics step still receives the 29-dim
        # tracker output via super().step(tracker_action).
        # ------------------------------------------------------------------
        hl_dim: int = getattr(cfg, "high_level_action_dim", 64)
        _hl_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(hl_dim,), dtype=np.float32
        )
        self.single_action_space = _hl_space
        # Some wrappers read .action_space instead of .single_action_space.
        self.action_space = _hl_space

        # ------------------------------------------------------------------
        # Motion loader (optional — omitted during play without --motion_manifest)
        # ------------------------------------------------------------------
        self._motion_loader: AmpMotionLoader | None = None
        if _has_motion_manifest(cfg.motion_manifest):
            self._motion_loader = AmpMotionLoader(
                manifest=cfg.motion_manifest,
                device=self.device,
                mirror=getattr(cfg, "amp_mirror_augmentation", True),
                joint_names=joint_names,
                body_names=body_names,
            )

        # ------------------------------------------------------------------
        # DOF / body index mappings between the loader and the articulation
        # ------------------------------------------------------------------
        self._ref_body_idx_art = body_names.index(cfg.reference_body)
        self._key_body_idx_art = [body_names.index(n) for n in cfg.key_body_names]

        if self._motion_loader is not None:
            self._motion_dof_idx   = self._motion_loader.get_dof_index(joint_names)
            self._ref_body_idx_mot = self._motion_loader.get_body_index([cfg.reference_body])[0]
            self._key_body_idx_mot = self._motion_loader.get_body_index(cfg.key_body_names)
        else:
            self._motion_dof_idx = None
            self._ref_body_idx_mot = None
            self._key_body_idx_mot = None

        # ------------------------------------------------------------------
        # AMP obs space and rolling buffer
        # ------------------------------------------------------------------
        self._amp_obs_per_frame: int = cfg.amp_observation_space   # 86
        self._num_amp_frames:    int = cfg.num_amp_observations     # 2
        self._amp_obs_flat_size: int = self._amp_obs_per_frame * self._num_amp_frames  # 172

        self.amp_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._amp_obs_flat_size,), dtype=np.float32
        )
        self.amp_observation_buffer = torch.zeros(
            (self.num_envs, self._num_amp_frames, self._amp_obs_per_frame),
            device=self.device,
        )

        # RSI fraction: fraction of resets that use Reference State Init.
        self._rsi_fraction: float = (
            0.0 if self._motion_loader is None else getattr(cfg, "rsi_fraction", 0.5)
        )

        # ------------------------------------------------------------------
        # Startup verification log
        # ------------------------------------------------------------------
        _expected_tracker_obs = 160  # 29+29+3+6+3+3+29+29+29
        assert self._frozen_tracker.num_obs == _expected_tracker_obs, (
            f"[LocomotionAmpEnv] Frozen tracker expects {self._frozen_tracker.num_obs}-dim obs "
            f"but {_expected_tracker_obs}-dim is required. Check the checkpoint."
        )
        print(
            f"[LocomotionAmpEnv] Hierarchical AMP env ready:\n"
            f"  frozen tracker obs_dim  = {self._frozen_tracker.num_obs}\n"
            f"  frozen tracker act_dim  = {self._frozen_tracker.num_actions}\n"
            f"  high-level action space = {hl_dim}\n"
            f"  AMP obs flat size       = {self._amp_obs_flat_size}"
        )

    # ------------------------------------------------------------------
    # Reference decoding helpers
    # ------------------------------------------------------------------

    def _decode_reference(self, hl_action: torch.Tensor):
        """Decode 64-dim HL action into tracker reference components.

        Returns:
            anchor_pos_b:  (N, 3)  reference anchor position in robot-anchor frame
            anchor_ori_6d: (N, 6)  reference anchor orientation (first 2 rot-mat cols)
            ref_joint_pos: (N, 29) reference joint positions
            ref_joint_vel: (N, 29) reference joint velocities
        """
        # action is pre-clamped to [-2.5, 2.5] in step() before this call.
        robot = self.scene["robot"]

        # [0:3] anchor position offset in robot anchor frame
        anchor_pos_b = hl_action[:, 0:3] * self._hl_anchor_pos_scale

        # [3:6] anchor orientation as axis-angle → orthonormal 6D representation
        rotvec = hl_action[:, 3:6] * self._hl_anchor_rot_scale
        anchor_ori_6d = _rotvec_to_6d(rotvec)

        # [6:35] joint position residual centred on default pose
        default_jpos = robot.data.default_joint_pos  # (N, 29) — up-to-date per env
        ref_joint_pos = default_jpos + self._hl_joint_pos_scale * hl_action[:, 6:35]

        # [35:64] reference joint velocities
        ref_joint_vel = self._hl_joint_vel_scale * hl_action[:, 35:64]

        return anchor_pos_b, anchor_ori_6d, ref_joint_pos, ref_joint_vel

    def _build_tracker_obs(
        self,
        anchor_pos_b: torch.Tensor,   # (N, 3)
        anchor_ori_6d: torch.Tensor,  # (N, 6)
        ref_joint_pos: torch.Tensor,  # (N, 29)
        ref_joint_vel: torch.Tensor,  # (N, 29)
    ) -> torch.Tensor:                # (N, 160)
        """Assemble the 160-dim tracker observation in the exact term order
        used by the tracking env's ``PolicyCfg``:

        command (ref_jpos+ref_jvel=58) | anchor_pos_b(3) | anchor_ori_b(6)
        | base_lin_vel(3) | base_ang_vel(3) | joint_pos_rel(29) | joint_vel(29)
        | last_actions(29)
        """
        robot = self.scene["robot"]
        return torch.cat(
            [
                ref_joint_pos,                                         # 29
                ref_joint_vel,                                         # 29
                anchor_pos_b,                                          # 3
                anchor_ori_6d,                                         # 6
                robot.data.root_lin_vel_b,                             # 3
                robot.data.root_ang_vel_b,                             # 3
                robot.data.joint_pos - robot.data.default_joint_pos,   # 29
                robot.data.joint_vel,                                  # 29
                self._last_tracker_action,                             # 29
            ],
            dim=-1,
        )

    # ------------------------------------------------------------------
    # step() — hierarchical two-level execution
    # ------------------------------------------------------------------

    def step(self, action: torch.Tensor):
        """Execute one hierarchical step.

        1. Decode the 64-dim high-level action into a reference frame.
        2. Build the 160-dim tracker observation.
        3. Run the frozen tracker to get 29 joint targets.
        4. Pass the joint targets through the standard manager step.
        5. Attach the AMP observation to the info dict.
        """
        # Clamp here so that both _decode_reference and the logging block below
        # operate on the same bounded values.  The mdp.action_l2 / action_rate_l2
        # reward terms penalise only the 29-dim tracker action, not this 64-dim
        # output, so without the clamp the raw HL output can grow unboundedly while
        # the actual joint references remain bounded — making the logged norms
        # misleadingly large.
        action = action.clamp(-2.5, 2.5)

        anchor_pos_b, anchor_ori_6d, ref_joint_pos, ref_joint_vel = self._decode_reference(action)
        tracker_obs = self._build_tracker_obs(anchor_pos_b, anchor_ori_6d, ref_joint_pos, ref_joint_vel)

        # Frozen tracker inference (no grad, eval mode)
        tracker_action = self._frozen_tracker.act(tracker_obs)

        # Persist tracker action for use in the next step's tracker obs
        self._last_tracker_action.copy_(tracker_action)

        # Physics step: tracker_action is 29-dim → JointPositionAction processes it
        obs_dict, reward, terminated, truncated, info = super().step(tracker_action)
        self._update_amp_buffer()
        info["amp_obs"] = self.amp_observation_buffer.view(self.num_envs, -1)

        # ------------------------------------------------------------------
        # Hierarchical training metrics → TensorBoard via info["log"]
        # These appear as "Info / <key>" scalars in TensorBoard.
        # ------------------------------------------------------------------
        robot   = self.scene["robot"]
        cmd     = self.command_manager.get_command("base_velocity")  # (N, ≥3)
        lin_vel = robot.data.root_lin_vel_b                          # (N, 3)
        ang_vel = robot.data.root_ang_vel_b                          # (N, 3)

        if "log" not in info:
            info["log"] = {}
        info["log"].update({
            # velocity-tracking error (mean absolute, across envs)
            "vel_err_x":             torch.abs(lin_vel[:, 0] - cmd[:, 0]).mean(),
            "vel_err_y":             torch.abs(lin_vel[:, 1] - cmd[:, 1]).mean(),
            "vel_err_yaw":           torch.abs(ang_vel[:, 2] - cmd[:, 2]).mean(),
            # high-level action statistics
            "hl_action_norm":        action.norm(dim=-1).mean(),
            "hl_jpos_residual_norm": action[:, 6:35].norm(dim=-1).mean(),
            "hl_jvel_norm":          action[:, 35:64].norm(dim=-1).mean(),
            # low-level tracker output statistics
            "tracker_action_norm":   tracker_action.norm(dim=-1).mean(),
        })

        return obs_dict, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # AMP buffer update (called after physics step / obs compute)
    # ------------------------------------------------------------------

    def _update_amp_buffer(self) -> None:
        robot = self.scene["robot"]
        # Context: commanded (vx, vy, ω_z)
        cmd = self.command_manager.get_command("base_velocity")  # (N, 3)
        frame = _compute_amp_obs_frame(
            dof_pos      = robot.data.joint_pos,
            dof_vel      = robot.data.joint_vel,
            root_pos     = robot.data.body_pos_w[:, self._ref_body_idx_art],
            root_quat    = robot.data.body_quat_w[:, self._ref_body_idx_art],
            root_lin_vel = robot.data.body_lin_vel_w[:, self._ref_body_idx_art],
            root_ang_vel = robot.data.body_ang_vel_w[:, self._ref_body_idx_art],
            key_body_pos = robot.data.body_pos_w[:, self._key_body_idx_art],
            context_vel  = cmd,
        )
        # Shift history: slot 0 = most recent, slot H-1 = oldest.
        self.amp_observation_buffer = torch.roll(self.amp_observation_buffer, shifts=1, dims=1)
        self.amp_observation_buffer[:, 0] = frame

    # ------------------------------------------------------------------
    # collect_reference_motions() — called by skrl's AMP agent
    # ------------------------------------------------------------------

    def collect_reference_motions(
        self, num_samples: int, current_times: np.ndarray | None = None
    ) -> torch.Tensor:
        """Return (num_samples, amp_obs_flat_size) tensor of reference transitions."""
        if self._motion_loader is None:
            raise RuntimeError(
                "collect_reference_motions() requires motion_manifest (training only)."
            )
        loader = self._motion_loader
        if current_times is None:
            clip_indices, current_times = loader.sample_times(num_samples)
        else:
            clip_indices = np.random.choice(
                len(loader._clips), size=num_samples, p=loader._probs
            )

        frames_list: list[torch.Tensor] = []
        for h in range(self._num_amp_frames):
            t_h = np.clip(current_times - h * loader.dt, 0.0, None)
            (dof_pos, dof_vel, body_pos, body_rot, body_lv, body_av) = loader.sample(
                num_samples, clip_indices=clip_indices, times=t_h
            )
            ref_lv = body_lv[:, self._ref_body_idx_mot]   # (N, 3)
            ref_av = body_av[:, self._ref_body_idx_mot]   # (N, 3)
            context_vel = torch.cat([ref_lv[:, :2], ref_av[:, 2:3]], dim=-1)  # (N, 3)
            frame = _compute_amp_obs_frame(
                dof_pos      = dof_pos[:, self._motion_dof_idx],
                dof_vel      = dof_vel[:, self._motion_dof_idx],
                root_pos     = body_pos[:, self._ref_body_idx_mot],
                root_quat    = body_rot[:, self._ref_body_idx_mot],
                root_lin_vel = body_lv[:, self._ref_body_idx_mot],
                root_ang_vel = body_av[:, self._ref_body_idx_mot],
                key_body_pos = body_pos[:, self._key_body_idx_mot],
                context_vel  = context_vel,
            )
            frames_list.append(frame)

        stacked = torch.stack(frames_list, dim=1)  # (N, H, 86)
        return stacked.view(num_samples, -1)

    # ------------------------------------------------------------------
    # _reset_idx() — Reference State Init + tracker action buffer reset
    # ------------------------------------------------------------------

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == 0:
            super()._reset_idx(env_ids)
            return

        if self._motion_loader is None or self._rsi_fraction <= 0.0:
            super()._reset_idx(env_ids)
            self.amp_observation_buffer[env_ids] = 0.0
            self._last_tracker_action[env_ids] = 0.0
            return

        n = len(env_ids)
        n_rsi = int(n * self._rsi_fraction)

        if n_rsi > 0:
            rsi_local = env_ids[:n_rsi]
            self._reset_idx_rsi(rsi_local)

        normal_local = env_ids[n_rsi:]
        if len(normal_local) > 0:
            super()._reset_idx(normal_local)

        if n_rsi > 0:
            super()._reset_idx(rsi_local)
            self._apply_rsi_state(rsi_local)

        # Clear AMP buffer and tracker action history for all reset envs
        self.amp_observation_buffer[env_ids] = 0.0
        self._last_tracker_action[env_ids] = 0.0

    def _reset_idx_rsi(self, env_ids: torch.Tensor) -> None:
        """Called before the normal manager reset; stores RSI state for later application."""
        n = len(env_ids)
        loader = self._motion_loader
        clip_indices, times = loader.sample_times(n)
        (dof_pos, dof_vel, body_pos, body_rot, body_lv, body_av) = loader.sample(
            n, clip_indices=clip_indices, times=times
        )
        self._rsi_pending = {
            "env_ids": env_ids,
            "dof_pos": dof_pos[:, self._motion_dof_idx],
            "dof_vel": dof_vel[:, self._motion_dof_idx],
            "root_pos": body_pos[:, self._ref_body_idx_mot],
            "root_quat": body_rot[:, self._ref_body_idx_mot],
            "root_lv":  body_lv[:, self._ref_body_idx_mot],
            "root_av":  body_av[:, self._ref_body_idx_mot],
            "times": times,
            "clip_indices": clip_indices,
        }

    def _apply_rsi_state(self, env_ids: torch.Tensor) -> None:
        """Overwrite joint/root state with the previously sampled RSI motion frame."""
        if not hasattr(self, "_rsi_pending"):
            return
        p = self._rsi_pending
        robot = self.scene["robot"]

        root_state = robot.data.default_root_state[env_ids].clone()
        origins = self.scene.env_origins[env_ids]
        root_state[:, :3]   = p["root_pos"] + origins
        root_state[:, 2]   += 0.05
        root_state[:, 3:7]  = p["root_quat"]
        root_state[:, 7:10] = p["root_lv"]
        root_state[:, 10:13] = p["root_av"]

        robot.write_root_link_pose_to_sim(root_state[:, :7], env_ids)
        robot.write_root_com_velocity_to_sim(root_state[:, 7:], env_ids)
        robot.write_joint_state_to_sim(p["dof_pos"], p["dof_vel"], None, env_ids)

        ref_obs = self.collect_reference_motions(len(env_ids), p["times"])
        self.amp_observation_buffer[env_ids] = ref_obs.view(len(env_ids), self._num_amp_frames, -1)

        del self._rsi_pending
