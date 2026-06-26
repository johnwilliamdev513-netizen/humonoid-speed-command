"""SKRL Runner that uses the AMP agent with reward-decomposition logging."""

from __future__ import annotations

from typing import Type

from skrl.utils.runner.torch import Runner

from whole_body_tracking.utils.amp_agent import AmpAgentWithRewardLogging


class AmpRunner(Runner):
    """Runner that swaps the default AMP agent for :class:`AmpAgentWithRewardLogging`."""

    def _component(self, name: str) -> Type:
        if name.lower() == "amp":
            return AmpAgentWithRewardLogging
        return super()._component(name)
