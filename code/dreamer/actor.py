from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from dreamer.env import State
from dreamer.latent.attention import AttentionPooler
from dreamer.latent.base import LatentSpace, LatentSpec, LatentState


@dataclass(frozen=True, slots=True, kw_only=True)
class ActorDecision:
    cell_idx: int
    logits: torch.Tensor | None = None
    probs: torch.Tensor | None = None
    metadata: dict = field(default_factory=dict)


class CellSelector:
    """Rollout-time cell selector: operates on raw env State + plan_text."""

    def choose_cell(self, state: State, plan_text: str | None = None) -> ActorDecision:
        raise NotImplementedError

    def batch_choose_cell(
        self,
        states: list[State],
        plan_texts: list[str | None],
    ) -> list[ActorDecision]:
        return [self.choose_cell(s, p) for s, p in zip(states, plan_texts)]


class HeuristicCellSelector(CellSelector):
    def __init__(self, mode: str = "first_empty"):
        if mode not in {"first_empty", "next", "fixed"}:
            raise ValueError(f"unknown HeuristicCellSelector mode: {mode!r}")

        self.mode = mode

    def choose_cell(self, state: State, plan_text: str | None = None) -> ActorDecision:
        if self.mode == "first_empty":
            for idx, cell in enumerate(state.cells):
                if cell == "":
                    return ActorDecision(cell_idx=idx)

            return ActorDecision(cell_idx=state.step_idx % len(state.cells))

        if self.mode == "next":
            return ActorDecision(cell_idx=state.step_idx % len(state.cells))

        return ActorDecision(cell_idx=0)


class Actor(nn.Module):
    """Latent-space actor with a single head: categorical over C cells.

    Used both inside imagination (REINFORCE) and as the rollout-time cell selector
    (wrapped by NeuralActorSelector below).
    """

    def __init__(self, spec: LatentSpec):
        super().__init__()
        self.spec = spec
        self.plan_pooler = AttentionPooler(depth=spec.depth)
        self.query_proj = nn.Linear(spec.depth * 2, spec.depth)

    def forward(self, state: LatentState, plan: torch.Tensor) -> torch.Tensor:
        if state.cells is None:
            raise ValueError("Actor requires state.cells to score per-cell logits")

        device = plan.device
        plan_mask = torch.ones(plan.shape[0], dtype=torch.bool, device=device)
        plan_pooled = self.plan_pooler(plan.unsqueeze(0), plan_mask.unsqueeze(0)).squeeze(0)
        query = self.query_proj(torch.cat([state.global_state, plan_pooled], dim=-1))

        return state.cells @ query

    def select_cell(
        self,
        state: LatentState,
        plan: torch.Tensor,
        sample: bool = False,
    ) -> tuple[int, torch.Tensor]:
        logits = self.forward(state, plan)
        if sample:
            probs = F.softmax(logits, dim=-1)
            cell_idx = int(torch.multinomial(probs, num_samples=1).item())
        else:
            cell_idx = int(torch.argmax(logits).item())

        return cell_idx, logits


class NeuralActorSelector(CellSelector):
    """Wraps neural Actor as a rollout-time CellSelector.

    Encodes raw state + plan_text via latent_space, runs Actor.select_cell,
    returns ActorDecision with logits/probs detached for the trace.
    """

    def __init__(self, actor: Actor, latent_space: LatentSpace, sample: bool = True):
        self.actor = actor
        self.latent_space = latent_space
        self.sample = sample

    @torch.no_grad()
    def choose_cell(self, state: State, plan_text: str | None = None) -> ActorDecision:
        plan_text = plan_text or ""
        latent_state = self.latent_space.encode_state(state, plan_text=plan_text)
        plan_latent = self.latent_space.encode_plan_text(plan_text)
        cell_idx, logits = self.actor.select_cell(latent_state, plan_latent, sample=self.sample)
        probs = F.softmax(logits, dim=-1)

        return ActorDecision(
            cell_idx=cell_idx,
            logits=logits.detach().cpu(),
            probs=probs.detach().cpu(),
        )