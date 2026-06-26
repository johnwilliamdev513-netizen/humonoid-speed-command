"""Curriculum terms for the AMP locomotion task.

These functions are registered as ``CurriculumTermCfg`` entries and called by
Isaac Lab's ``CurriculumManager`` at the end of every update step.

Each function receives ``(env, env_ids)`` and must return a scalar metric
(float or 0-dim Tensor) that the manager logs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Command-range curriculum
# ---------------------------------------------------------------------------

def widen_velocity_commands(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    *,
    num_steps: int = 3000,
    x_min_final: float = -1.0,
    x_max_final: float = 2.0,
    y_final: float = 0.5,
    z_final: float = 1.5,
    x_min_init: float = -0.5,
    x_max_init: float = 0.5,
    y_init: float = 0.3,
    z_init: float = 0.5,
) -> torch.Tensor:
    """Linearly widen velocity command ranges from narrow (Stage 0) to full (Stage 1+).

    The curriculum manager calls this every update step.  After ``num_steps``
    curriculum steps the ranges reach their final values and stay there.

    ``lin_vel_x`` is interpolated independently on each bound so the envelope
    can be asymmetric (e.g. ``vx ∈ [-1, 2]`` for faster forward than backward).

    Returns the current normalised progress in [0, 1].
    """
    progress = min(env.common_step_counter / num_steps, 1.0)

    x_min = x_min_init + progress * (x_min_final - x_min_init)
    x_max = x_max_init + progress * (x_max_final - x_max_init)
    y = y_init + progress * (y_final - y_init)
    z = z_init + progress * (z_final - z_init)

    cmd_cfg = env.command_manager.get_term("base_velocity").cfg
    cmd_cfg.ranges.lin_vel_x = (x_min, x_max)
    cmd_cfg.ranges.lin_vel_y = (-y, y)
    cmd_cfg.ranges.ang_vel_z = (-z, z)

    return torch.tensor(progress, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Domain-randomisation ramp  (push magnitude)
# ---------------------------------------------------------------------------

def ramp_push_velocity(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    *,
    start_step: int = 5000,
    ramp_steps: int = 2500,
    final_xy:   float = 0.5,
    final_z:    float = 0.2,
    final_rot:  float = 0.52,
) -> torch.Tensor:
    """Gradually increase push disturbance magnitude starting at ``start_step``.

    Before ``start_step`` the push velocity is zero.  After ``start_step +
    ramp_steps`` it reaches the ``final_*`` values.

    Returns normalised ramp progress in [0, 1].
    """
    steps_after = env.common_step_counter - start_step
    progress = max(0.0, min(steps_after / ramp_steps, 1.0))

    xy  = progress * final_xy
    z   = progress * final_z
    rot = progress * final_rot

    try:
        push_term = env.event_manager.get_term("push_robot")
        vr = push_term.cfg.params["velocity_range"]
        vr["x"] = (-xy, xy)
        vr["y"] = (-xy, xy)
        vr["z"] = (-z,  z)
        vr["roll"]  = (-rot, rot)
        vr["pitch"] = (-rot, rot)
        vr["yaw"]   = (-rot * 1.5, rot * 1.5)
    except (AttributeError, KeyError):
        pass  # term not present or already at full magnitude

    return torch.tensor(progress, dtype=torch.float32)
