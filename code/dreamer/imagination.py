from dataclasses import dataclass, field

import torch

from dreamer.actor import Actor, ReasoningAction
from dreamer.latent.base import LatentState
from dreamer.world_model import WorldModel


@dataclass(frozen=True, slots=True, kw_only=True)
class ImaginedStep:
    latent_state: LatentState
    action: ReasoningAction
    reward: torch.Tensor
    continue_logit: torch.Tensor
    next_latent_state: LatentState
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class ImaginedTrajectory:
    steps: list[ImaginedStep] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class ImaginationRunner:
    def __init__(self, world_model: WorldModel):
        self.world_model = world_model

    def imagine(
        self,
        start_state: LatentState,
        actor: Actor,
        horizon: int,
    ) -> ImaginedTrajectory:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

        steps: list[ImaginedStep] = []
        latent_state = start_state
        for _ in range(horizon):
            action = actor(latent_state)
            next_latent_state, reward, continue_logit = self.world_model(
                latent_state,
                action.selected_cell,
                action.plan,
                action.result,
            )
            steps.append(ImaginedStep(
                latent_state=latent_state,
                action=action,
                reward=reward,
                continue_logit=continue_logit,
                next_latent_state=next_latent_state,
            ))
            latent_state = next_latent_state

        return ImaginedTrajectory(steps=steps)