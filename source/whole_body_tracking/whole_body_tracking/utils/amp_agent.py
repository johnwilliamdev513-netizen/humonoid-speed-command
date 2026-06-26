"""SKRL AMP agent with explicit task/style reward logging to TensorBoard."""

from __future__ import annotations

import torch

from skrl.agents.torch.amp import AMP


class AmpAgentWithRewardLogging(AMP):
    """AMP agent that logs task, style, and combined reward decomposition.

    Metrics appear in TensorBoard under the ``Reward /`` group at each PPO
    update (every ``rollouts`` environment steps).
    """

    def _compute_amp_rewards(self, task_rewards: torch.Tensor, amp_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raw task and style rewards using the same formula as AMP."""
        with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            amp_logits, _, _ = self.discriminator.act(
                {"states": self._amp_state_preprocessor(amp_states)}, role="discriminator"
            )
            style_reward = -torch.log(
                torch.maximum(1 - 1 / (1 + torch.exp(-amp_logits)), torch.tensor(0.0001, device=self.device))
            )
            style_reward *= self._discriminator_reward_scale
            style_reward = style_reward.view(task_rewards.shape)
        return task_rewards, style_reward

    def _update(self, timestep: int, timesteps: int) -> None:
        rewards = self.memory.get_tensor_by_name("rewards")
        amp_states = self.memory.get_tensor_by_name("amp_states")
        task_reward, style_reward = self._compute_amp_rewards(rewards, amp_states)
        combined_reward = self._task_reward_weight * task_reward + self._style_reward_weight * style_reward

        self.track_data("Reward / task_reward (mean)", task_reward.mean().item())
        self.track_data("Reward / style_reward (mean)", style_reward.mean().item())
        self.track_data("Reward / combined_reward (mean)", combined_reward.mean().item())

        super()._update(timestep, timesteps)
