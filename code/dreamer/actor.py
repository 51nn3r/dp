import re
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from dreamer.env import State
from dreamer.latent.attention import AttentionPooler, AttentionStack
from dreamer.latent.base import LatentSpec, LatentState
from dreamer.prompts import ActorPromptBuilder
from nn.interfaces.qa_model import QAModel


@dataclass(frozen=True, slots=True, kw_only=True)
class ActorDecision:
    cell_idx: int
    logits: torch.Tensor | None = None
    probs: torch.Tensor | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReasoningAction:
    plan: torch.Tensor
    selected_cell: torch.Tensor
    selected_cell_idx: int
    result: torch.Tensor
    h: torch.Tensor
    h_mask: torch.Tensor
    cell_logits: torch.Tensor | None = None
    cell_probs: torch.Tensor | None = None
    metadata: dict = field(default_factory=dict)


class Actor(nn.Module):
    def forward(self, latent_state: LatentState) -> ReasoningAction:
        raise NotImplementedError


class CellSelector:
    def choose_cell(self, state: State, plan_text: str | None = None) -> ActorDecision:
        raise NotImplementedError


class LatentPlanGenerator(nn.Module):
    def __init__(
        self,
        spec: LatentSpec,
        attention_layers: int = 1,
        attention_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.spec = spec
        self.plan_queries = nn.Parameter(torch.randn(spec.plan_steps, spec.depth) * 0.02)
        self.cross_attention = AttentionStack(
            depth=spec.depth,
            n_layers=attention_layers,
            n_heads=attention_heads,
            dropout=dropout,
        )

    def forward(self, latent_state: LatentState) -> torch.Tensor:
        z = latent_state.z
        z_mask = latent_state.z_mask
        device = z.device
        T_p = self.spec.plan_steps
        queries_mask = torch.ones(T_p, dtype=torch.bool, device=device)
        combined = torch.cat([z, self.plan_queries], dim=0).unsqueeze(0)
        combined_mask = torch.cat([z_mask, queries_mask], dim=0).unsqueeze(0)
        encoded = self.cross_attention(combined, combined_mask).squeeze(0)

        return encoded[-T_p:]


class LatentCellSelector(nn.Module):
    def __init__(self, spec: LatentSpec):
        super().__init__()
        self.spec = spec
        self.plan_pooler = AttentionPooler(depth=spec.depth)
        self.query_proj = nn.Linear(spec.depth * 2, spec.depth)

    def forward(self, latent_state: LatentState, plan: torch.Tensor) -> torch.Tensor:
        if latent_state.cells is None:
            raise ValueError("LatentCellSelector requires latent_state.cells")

        device = plan.device
        plan_mask = torch.ones(plan.shape[0], dtype=torch.bool, device=device)
        plan_global = self.plan_pooler(plan.unsqueeze(0), plan_mask.unsqueeze(0)).squeeze(0)
        query = self.query_proj(torch.cat([latent_state.global_state, plan_global], dim=-1))

        return latent_state.cells @ query


class LatentResultGenerator(nn.Module):
    def __init__(
        self,
        spec: LatentSpec,
        attention_layers: int = 1,
        attention_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.spec = spec
        self.result_queries = nn.Parameter(torch.randn(spec.result_steps, spec.depth) * 0.02)
        self.cross_attention = AttentionStack(
            depth=spec.depth,
            n_layers=attention_layers,
            n_heads=attention_heads,
            dropout=dropout,
        )

    def forward(
        self,
        latent_state: LatentState,
        plan: torch.Tensor,
        selected_cell: torch.Tensor,
    ) -> torch.Tensor:
        z = latent_state.z
        z_mask = latent_state.z_mask
        device = z.device
        T_r = self.spec.result_steps
        plan_mask = torch.ones(plan.shape[0], dtype=torch.bool, device=device)
        cell_mask = torch.ones(selected_cell.shape[0], dtype=torch.bool, device=device)
        queries_mask = torch.ones(T_r, dtype=torch.bool, device=device)
        combined = torch.cat(
            [z, plan, selected_cell, self.result_queries], dim=0,
        ).unsqueeze(0)
        combined_mask = torch.cat(
            [z_mask, plan_mask, cell_mask, queries_mask], dim=0,
        ).unsqueeze(0)
        encoded = self.cross_attention(combined, combined_mask).squeeze(0)

        return encoded[-T_r:]


class LatentReasoningActor(Actor):
    def __init__(
        self,
        spec: LatentSpec,
        plan_generator: LatentPlanGenerator,
        cell_selector: LatentCellSelector,
        result_generator: LatentResultGenerator,
    ):
        super().__init__()
        self.spec = spec
        self.plan_generator = plan_generator
        self.cell_selector = cell_selector
        self.result_generator = result_generator

    def forward(self, latent_state: LatentState) -> ReasoningAction:
        plan = self.plan_generator(latent_state)
        cell_logits = self.cell_selector(latent_state, plan)
        cell_probs = F.softmax(cell_logits, dim=-1)
        selected_cell_idx = int(torch.argmax(cell_probs).item())
        selected_cell = self._cell_z_slice(latent_state.z, selected_cell_idx)
        result = self.result_generator(latent_state, plan, selected_cell)
        h, h_mask = self._compose_h(plan, selected_cell, result)

        return ReasoningAction(
            plan=plan,
            selected_cell=selected_cell,
            selected_cell_idx=selected_cell_idx,
            result=result,
            h=h,
            h_mask=h_mask,
            cell_logits=cell_logits,
            cell_probs=cell_probs,
        )

    def _cell_z_slice(self, z: torch.Tensor, cell_idx: int) -> torch.Tensor:
        start = self.spec.query_steps + cell_idx * self.spec.cell_steps
        end = start + self.spec.cell_steps

        return z[start:end]

    def _compose_h(
        self,
        plan: torch.Tensor,
        selected_cell: torch.Tensor,
        result: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = plan.device
        h_concat = torch.cat([plan, selected_cell, result], dim=0)
        h_mask_concat = torch.cat([
            torch.ones(plan.shape[0], dtype=torch.bool, device=device),
            torch.ones(selected_cell.shape[0], dtype=torch.bool, device=device),
            torch.ones(result.shape[0], dtype=torch.bool, device=device),
        ], dim=0)

        T_h = self.spec.transition_context_size
        cur = h_concat.shape[0]
        if cur == T_h:
            return h_concat, h_mask_concat
        if cur > T_h:
            return h_concat[:T_h], h_mask_concat[:T_h]

        n_pad = T_h - cur
        pad_tokens = torch.zeros(
            n_pad, h_concat.shape[1], device=device, dtype=h_concat.dtype,
        )
        pad_mask = torch.zeros(n_pad, dtype=torch.bool, device=device)

        return torch.cat([h_concat, pad_tokens], dim=0), torch.cat([h_mask_concat, pad_mask], dim=0)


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
        cell_idx = self._parse_cell_idx(answer)

        return ActorDecision(cell_idx=cell_idx, metadata={"raw_answer": answer})

    def _parse_cell_idx(self, answer: str) -> int:
        match = self._CELL_IDX_RE.search(answer)
        if match is None:
            raise ValueError(f"could not parse cell_idx from: {answer!r}")

        idx = int(match.group())
        if not 0 <= idx < self.n_cells:
            raise ValueError(f"cell_idx {idx} out of range [0, {self.n_cells})")

        return idx