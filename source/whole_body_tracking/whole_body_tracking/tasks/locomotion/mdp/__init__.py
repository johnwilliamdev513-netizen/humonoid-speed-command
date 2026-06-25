"""MDP terms for the locomotion velocity-tracking task.

Re-exports all standard Isaac Lab MDP terms plus the locomotion-specific
biped rewards (feet_air_time_positive_biped, feet_slide, track_lin_vel_xy_yaw_frame_exp,
track_ang_vel_z_world_exp) from isaaclab_tasks, and the project-local
AMP curriculum terms.
"""

from isaaclab.envs.mdp import *  # noqa: F401, F403
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from whole_body_tracking.tasks.locomotion.mdp.curriculums import (  # noqa: F401
    ramp_push_velocity,
    widen_velocity_commands,
)
