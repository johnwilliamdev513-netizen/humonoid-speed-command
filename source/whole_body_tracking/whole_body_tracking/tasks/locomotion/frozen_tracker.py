"""Frozen tracking policy wrapper for hierarchical AMP locomotion.

Loads a pre-trained rsl_rl tracking policy checkpoint and exposes a
single ``act(obs)`` method that runs the actor under ``inference_mode``
with no gradient tracking.

Expected checkpoint layout (standard rsl_rl ``OnPolicyRunner.save()``):
  model_state_dict:
    actor.0.weight / actor.0.bias   — first Linear layer (input -> 512)
    actor.2.weight / actor.2.bias   — second Linear (512 -> 256)
    actor.4.weight / actor.4.bias   — third Linear (256 -> 128)
    actor.6.weight / actor.6.bias   — output Linear (128 -> num_actions)
    actor_obs_normalizer._mean      — (1, num_obs)
    actor_obs_normalizer._var       — (1, num_obs)
    actor_obs_normalizer._std       — (1, num_obs)
    actor_obs_normalizer.count      — scalar
    std                             — (num_actions,)  [not used for inference]
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from rsl_rl.networks import EmpiricalNormalization, MLP


class FrozenTracker(nn.Module):
    """Frozen rsl_rl tracking policy.

    Loads actor weights + empirical observation normalizer from a ``.pt``
    checkpoint and exposes deterministic inference via ``act(obs)``.
    The module is set to ``eval()`` with ``requires_grad_(False)`` so it
    never participates in the high-level actor's gradient computations.
    """

    def __init__(self, checkpoint_path: str, device: str) -> None:
        super().__init__()

        path = os.path.abspath(checkpoint_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"[FrozenTracker] Tracking checkpoint not found: {path}\n"
                "Place the .pt file at that location or pass --tracking_checkpoint <path>."
            )

        ckpt = torch.load(path, map_location=device, weights_only=False)
        if "model_state_dict" not in ckpt:
            raise KeyError(
                f"[FrozenTracker] Expected 'model_state_dict' key in checkpoint: {path}"
            )
        sd = ckpt["model_state_dict"]

        # Auto-detect observation and action dimensions from the first/last
        # Linear layers of the actor MLP (keys: actor.0.weight, actor.6.weight).
        if "actor.0.weight" not in sd:
            raise KeyError(
                "[FrozenTracker] Cannot find 'actor.0.weight' in model_state_dict. "
                "Make sure the checkpoint is from an rsl_rl ActorCritic with actor_hidden_dims=[512,256,128]."
            )
        num_obs: int = sd["actor.0.weight"].shape[1]

        # Find last Linear layer key (highest even index before a .weight suffix)
        actor_weight_keys = sorted(
            [k for k in sd if k.startswith("actor.") and k.endswith(".weight")],
            key=lambda k: int(k.split(".")[1]),
        )
        last_actor_key = actor_weight_keys[-1]
        num_actions: int = sd[last_actor_key].shape[0]

        # Build MLP with the same hidden dims as the training config
        # (G1FlatPPORunnerCfg: actor_hidden_dims=[512, 256, 128])
        self.actor = MLP(num_obs, num_actions, [512, 256, 128], activation="elu")
        actor_sd = {k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")}
        self.actor.load_state_dict(actor_sd, strict=True)

        # Build normalizer (present when actor_obs_normalization=True in training)
        norm_keys = [k for k in sd if k.startswith("actor_obs_normalizer.")]
        if norm_keys:
            self.normalizer: nn.Module = EmpiricalNormalization(num_obs)
            norm_sd = {k[len("actor_obs_normalizer."):]: v for k, v in sd.items() if k.startswith("actor_obs_normalizer.")}
            self.normalizer.load_state_dict(norm_sd, strict=True)
        else:
            self.normalizer = nn.Identity()

        self.to(device)
        self.eval()
        self.requires_grad_(False)

        self.num_obs = num_obs
        self.num_actions = num_actions

        print(
            f"[FrozenTracker] Loaded checkpoint: num_obs={num_obs}, "
            f"num_actions={num_actions}, path={path}"
        )

    @torch.inference_mode()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Return deterministic action mean for *obs* (N, num_obs) -> (N, num_actions)."""
        return self.actor(self.normalizer(obs))
