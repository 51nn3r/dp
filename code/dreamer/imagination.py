from dataclasses import dataclass, field

import torch

from dreamer.actor import Actor
from dreamer.latent.base import LatentSpace, LatentState
from dreamer.world_model import WorldModel


@dataclass(frozen=True, slots=True, kw_only=True)
class ImaginedStep:
    state: LatentState
    plan: torch.Tensor          # frozen, from real trace
    cell_idx: int
    cell_logits: torch.Tensor
    cell_latent: torch.Tensor
    result: torch.Tensor        # frozen, from real trace
    reward: torch.Tensor
    continue_logit: torch.Tensor
    next_state: LatentState
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class ImaginedTrajectory:
    initial_state: LatentState
    steps: list[ImaginedStep] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class ImaginationRunner:
    """Runs H-step latent rollouts via WM, without env or LLM.

    plan_latents and result_latents are taken from the real trace (frozen
    "outputs of the trainable env"). Actor produces cell_idx per step,
    cell_latent is encoded by LatentSpace, WM transitions and predicts
    reward/continue.
    """

    def __init__(self, world_model: WorldModel, latent_space: LatentSpace):
        self.world_model = world_model
        self.latent_space = latent_space

    def imagine(
        self,
        start_state: LatentState,
        plan_latents: list[torch.Tensor],
        result_latents: list[torch.Tensor],
        actor: Actor,
        horizon: int,
        sample: bool = True,
    ) -> ImaginedTrajectory:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

        if len(plan_latents) < horizon or len(result_latents) < horizon:
            raise ValueError(
                f"need at least {horizon} plan/result latents; "
                f"got plan={len(plan_latents)} result={len(result_latents)}"
            )

        steps: list[ImaginedStep] = []
        state = start_state
        for t in range(horizon):
            plan = plan_latents[t]
            result = result_latents[t]
            cell_idx, cell_logits = actor.select_cell(state, plan, sample=sample)
            cell_latent = self.latent_space.encode_cell(cell_idx)
            next_state, reward, continue_logit = self.world_model(
                state, plan, cell_latent, result,
            )
            steps.append(ImaginedStep(
                state=state,
                plan=plan,
                cell_idx=cell_idx,
                cell_logits=cell_logits,
                cell_latent=cell_latent,
                result=result,
                reward=reward,
                continue_logit=continue_logit,
                next_state=next_state,
            ))
            state = next_state

        return ImaginedTrajectory(initial_state=start_state, steps=steps)