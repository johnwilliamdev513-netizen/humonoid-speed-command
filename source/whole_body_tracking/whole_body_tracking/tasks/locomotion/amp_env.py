"""AMP-augmented ManagerBasedRLEnv for the G1 velocity-locomotion task.

``LocomotionAmpEnv`` is a thin subclass of ``ManagerBasedRLEnv`` that keeps the
full manager-based MDP (commands, rewards, events, observations) defined in
``LocomotionAmpEnvCfg`` and adds only the AMP plumbing required by skrl's AMP
agent:

* ``amp_observation_space``  – gymnasium.spaces.Box advertised on the env.
* ``amp_observation_buffer`` – rolling (num_envs, H, amp_obs_per_frame) buffer.
* ``collect_reference_motions()`` – samples (N, H*amp_obs_per_frame) tensors
  from the curated motion dataset for the discriminator.
* ``step()`` override – attaches ``info["amp_obs"]`` after every environment step.
* Optional Reference State Init (RSI) – on reset, a configurable fraction of
  environments can be initialised to random frames from the motion dataset so the
  policy starts in human-like poses.

The manager reward sum becomes the AMP *task reward*; skrl computes::

    r_total = w_task * r_task + w_style * r_style(discriminator)
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply

from whole_body_tracking.tasks.locomotion.mdp.motion_loader import AmpMotionLoader


# ---------------------------------------------------------------------------
# Per-frame AMP observation (83-dim for G1 with 4 key bodies)
# dof_pos(29) + dof_vel(29) + root_height(1) + root_tang_norm(6)
# + root_lin_vel(3) + root_ang_vel(3) + 4*key_body_pos_rel(12) = 83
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
) -> torch.Tensor:                   # (N, 83)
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
        ],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# Environment class
# ---------------------------------------------------------------------------

class LocomotionAmpEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv subclass exposing the AMP interface for skrl."""

    # cfg is typed by the subclass's configclass; we refer to it generically.

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # ------------------------------------------------------------------
        # Motion loader
        # ------------------------------------------------------------------
        self._motion_loader = AmpMotionLoader(
            manifest=cfg.motion_manifest,
            device=self.device,
            mirror=getattr(cfg, "amp_mirror_augmentation", True),
        )

        # ------------------------------------------------------------------
        # DOF / body index mappings between the loader and the articulation
        # ------------------------------------------------------------------
        robot = self.scene["robot"]
        joint_names: list[str] = robot.data.joint_names
        body_names:  list[str] = robot.data.body_names

        self._motion_dof_idx   = self._motion_loader.get_dof_index(joint_names)
        self._ref_body_idx_art = body_names.index(cfg.reference_body)
        self._ref_body_idx_mot = self._motion_loader.get_body_index([cfg.reference_body])[0]

        self._key_body_idx_art = [body_names.index(n) for n in cfg.key_body_names]
        self._key_body_idx_mot = self._motion_loader.get_body_index(cfg.key_body_names)

        # ------------------------------------------------------------------
        # AMP obs space and rolling buffer
        # ------------------------------------------------------------------
        self._amp_obs_per_frame: int = cfg.amp_observation_space   # 83
        self._num_amp_frames:    int = cfg.num_amp_observations     # 2
        self._amp_obs_flat_size: int = self._amp_obs_per_frame * self._num_amp_frames  # 166

        self.amp_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._amp_obs_flat_size,), dtype=np.float32
        )
        self.amp_observation_buffer = torch.zeros(
            (self.num_envs, self._num_amp_frames, self._amp_obs_per_frame),
            device=self.device,
        )

        # RSI fraction: fraction of resets that use Reference State Init.
        self._rsi_fraction: float = getattr(cfg, "rsi_fraction", 0.5)

    # ------------------------------------------------------------------
    # step() — attach amp_obs to extras after each manager step
    # ------------------------------------------------------------------

    def step(self, action: torch.Tensor):
        obs_dict, reward, terminated, truncated, info = super().step(action)
        self._update_amp_buffer()
        info["amp_obs"] = self.amp_observation_buffer.view(self.num_envs, -1)
        return obs_dict, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # AMP buffer update (called after physics step / obs compute)
    # ------------------------------------------------------------------

    def _update_amp_buffer(self) -> None:
        robot = self.scene["robot"]
        frame = _compute_amp_obs_frame(
            dof_pos     = robot.data.joint_pos,
            dof_vel     = robot.data.joint_vel,
            root_pos    = robot.data.body_pos_w[:, self._ref_body_idx_art],
            root_quat   = robot.data.body_quat_w[:, self._ref_body_idx_art],
            root_lin_vel= robot.data.body_lin_vel_w[:, self._ref_body_idx_art],
            root_ang_vel= robot.data.body_ang_vel_w[:, self._ref_body_idx_art],
            key_body_pos= robot.data.body_pos_w[:, self._key_body_idx_art],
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
        """Return (num_samples, amp_obs_flat_size) tensor of reference transitions.

        Samples *num_samples* starting times uniformly from the motion dataset,
        then builds a H-frame history for each sample (going backwards by dt).
        """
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
            frame = _compute_amp_obs_frame(
                dof_pos      = dof_pos[:, self._motion_dof_idx],
                dof_vel      = dof_vel[:, self._motion_dof_idx],
                root_pos     = body_pos[:, self._ref_body_idx_mot],
                root_quat    = body_rot[:, self._ref_body_idx_mot],
                root_lin_vel = body_lv[:, self._ref_body_idx_mot],
                root_ang_vel = body_av[:, self._ref_body_idx_mot],
                key_body_pos = body_pos[:, self._key_body_idx_mot],
            )
            frames_list.append(frame)

        # Stack along the history dimension then flatten: (N, H*83).
        stacked = torch.stack(frames_list, dim=1)  # (N, H, 83)
        return stacked.view(num_samples, -1)

    # ------------------------------------------------------------------
    # _reset_idx() — Reference State Init for a fraction of resets
    # ------------------------------------------------------------------

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == 0:
            super()._reset_idx(env_ids)
            return

        n = len(env_ids)
        n_rsi = int(n * self._rsi_fraction)

        # --- RSI subset ---
        if n_rsi > 0:
            rsi_local = env_ids[:n_rsi]
            self._reset_idx_rsi(rsi_local)

        # --- normal subset (manager-based reset) ---
        normal_local = env_ids[n_rsi:]
        if len(normal_local) > 0:
            super()._reset_idx(normal_local)

        # Also call normal reset for RSI envs so manager state is consistent,
        # then overwrite root/joint state from the motion clip.
        if n_rsi > 0:
            super()._reset_idx(rsi_local)
            self._apply_rsi_state(rsi_local)

        # Clear AMP buffer for all reset envs.
        self.amp_observation_buffer[env_ids] = 0.0

    def _reset_idx_rsi(self, env_ids: torch.Tensor) -> None:
        """Called before the normal manager reset; stores RSI state for later application."""
        n = len(env_ids)
        loader = self._motion_loader
        clip_indices, times = loader.sample_times(n)
        (dof_pos, dof_vel, body_pos, body_rot, body_lv, body_av) = loader.sample(
            n, clip_indices=clip_indices, times=times
        )
        # Store for _apply_rsi_state which runs after super()._reset_idx.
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

        # Root state: [pos(3), quat(4), lin_vel(3), ang_vel(3)]
        root_state = robot.data.default_root_state[env_ids].clone()
        origins = self.scene.env_origins[env_ids]
        root_state[:, :3]  = p["root_pos"] + origins
        root_state[:, 2]  += 0.05          # slight lift to avoid ground penetration
        root_state[:, 3:7] = p["root_quat"]
        root_state[:, 7:10] = p["root_lv"]
        root_state[:, 10:13] = p["root_av"]

        robot.write_root_link_pose_to_sim(root_state[:, :7], env_ids)
        robot.write_root_com_velocity_to_sim(root_state[:, 7:], env_ids)
        robot.write_joint_state_to_sim(p["dof_pos"], p["dof_vel"], None, env_ids)

        # Pre-fill AMP buffer from the same clip segment.
        ref_obs = self.collect_reference_motions(len(env_ids), p["times"])
        self.amp_observation_buffer[env_ids] = ref_obs.view(len(env_ids), self._num_amp_frames, -1)

        del self._rsi_pending
