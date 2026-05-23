import re
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from dreamer.env import State
from dreamer.latent.attention import AttentionPooler
from dreamer.latent.base import LatentSpec, LatentState
from dreamer.prompts import ActorPromptBuilder
from nn.interfaces.qa_model import QAModel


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
        # default = sequential loop; subclasses override for true batched LLM calls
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


class LLMCellActor(CellSelector):
    _CELL_IDX_RE = re.compile(r"\d+")

    def __init__(
        self,
        qa_model: QAModel,
        prompt_builder: ActorPromptBuilder,
        n_cells: int,
    ):
        if n_cells < 1:
            raise ValueError(f"n_cells must be >= 1, got {n_cells}")

        self.qa_model = qa_model
        self.prompt_builder = prompt_builder
        self.n_cells = n_cells

    def choose_cell(self, state: State, plan_text: str | None = None) -> ActorDecision:
        if plan_text is None:
            raise ValueError("LLMCellActor requires plan_text")

        prompt = self.prompt_builder.build(state, plan_text)
        answer = self.qa_model.answer(prompt)
        return self._decision_from_answer(answer, state)

    def batch_choose_cell(
        self,
        states: list[State],
        plan_texts: list[str | None],
    ) -> list[ActorDecision]:
        if not states:
            return []

        prompts: list[str] = []
        for s, p in zip(states, plan_texts):
            if p is None:
                raise ValueError("LLMCellActor requires plan_text for every state")

            prompts.append(self.prompt_builder.build(s, p))

        answers = self.qa_model.batch_answer(prompts)
        return [self._decision_from_answer(a, s) for a, s in zip(answers, states)]

    def _decision_from_answer(self, answer: str, state: State) -> ActorDecision:
        cell_idx, raw_idx = self._parse_cell_idx(answer, state)
        meta = {"raw_answer": answer}
        if raw_idx != cell_idx:
            meta["raw_idx"] = raw_idx
            meta["out_of_range"] = True

        return ActorDecision(cell_idx=cell_idx, metadata=meta)

    def _parse_cell_idx(self, answer: str, state: State) -> tuple[int, int]:
        # small LLMs frequently output out-of-range or junk; fall back to first_empty
        match = self._CELL_IDX_RE.search(answer)
        if match is None:
            return self._first_empty(state), -1

        idx = int(match.group())
        if 0 <= idx < self.n_cells:
            return idx, idx
        # out-of-range — pick first empty cell so the rollout keeps going
        return self._first_empty(state), idx

    def _first_empty(self, state: State) -> int:
        for i, cell in enumerate(state.cells):
            if cell == "":
                return i
        return state.step_idx % self.n_cells


class Actor(nn.Module):
    """Latent-space actor with a single head: categorical over C cells.

    Used inside imagination. Reads state global summary + pooled plan latent,
    projects into a per-cell logit vector via dot product with cell embeddings.
    """

    def __init__(self, spec: LatentSpec):
        super().__init__()
        self.spec = spec
        self.plan_pooler = AttentionPooler(depth=spec.depth)
        # query = Linear(cat[state.global_state, plan_pooled])
        self.query_proj = nn.Linear(spec.depth * 2, spec.depth)

    def forward(self, state: LatentState, plan: torch.Tensor) -> torch.Tensor:
        if state.cells is None:
            raise ValueError("Actor requires state.cells to score per-cell logits")

        device = plan.device
        plan_mask = torch.ones(plan.shape[0], dtype=torch.bool, device=device)
        plan_pooled = self.plan_pooler(plan.unsqueeze(0), plan_mask.unsqueeze(0)).squeeze(0)
        query = self.query_proj(torch.cat([state.global_state, plan_pooled], dim=-1))
        # state.cells: [C, D], query: [D] → logits: [C]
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