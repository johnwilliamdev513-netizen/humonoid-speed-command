from rsl_rl.env import VecEnv
from rsl_rl.runners.on_policy_runner import OnPolicyRunner


class MotionOnPolicyRunner(OnPolicyRunner):
    """Thin subclass of OnPolicyRunner used by both the tracking and locomotion tasks.

    The only behavioural change is that checkpoint saving does not attempt any
    external artifact upload (WandB has been removed from this project).
    All standard RSL-RL save/load/log logic is inherited unchanged.
    """

    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"
    ):
        super().__init__(env, train_cfg, log_dir, device)
