from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True, kw_only=True)
class LossWeights:
    reconstruction_loss: float = 1.0
    world_model_loss: float = 1.0
    reward_loss: float = 1.0
    continue_loss: float = 1.0
    actor_loss: float = 1.0
    value_loss: float = 1.0
    actor_critic_loss: float = 1.0
    plan_critic_loss: float = 1.0
    result_critic_loss: float = 1.0
    omi_loss: float = 1.0
    entropy_loss: float = 0.01


class DreamerLosses:
    def __init__(self, weights: LossWeights):
        self.weights = weights

    def compute_total_loss(self, **losses: torch.Tensor) -> torch.Tensor:
        if not losses:
            raise ValueError("compute_total_loss called with no losses")

        total: torch.Tensor | None = None

        for name, value in losses.items():
            if not hasattr(self.weights, name):
                raise ValueError(f"unknown loss: {name!r}")

            weight = getattr(self.weights, name)
            sign = -1.0 if name == "entropy_loss" else 1.0
            contribution = sign * weight * value
            total = contribution if total is None else total + contribution

        return total