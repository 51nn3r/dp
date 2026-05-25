from dataclasses import dataclass, field

import torch
from torch import nn

from dreamer.env import State
from dreamer.traces import EpisodeTrace, StepTrace


@dataclass(frozen=True, slots=True, kw_only=True)
class LatentSpec:
    local_context_size: int
    memory_steps: int
    depth: int
    n_cells: int
    num_item_types: int
    embedding_dim: int
    feature_dim: int
    query_steps: int
    cell_steps: int
    plan_steps: int
    result_steps: int

    def __post_init__(self) -> None:
        for name, value in (
            ("local_context_size", self.local_context_size),
            ("memory_steps", self.memory_steps),
            ("depth", self.depth),
            ("n_cells", self.n_cells),
            ("num_item_types", self.num_item_types),
            ("embedding_dim", self.embedding_dim),
            ("feature_dim", self.feature_dim),
            ("query_steps", self.query_steps),
            ("cell_steps", self.cell_steps),
            ("plan_steps", self.plan_steps),
            ("result_steps", self.result_steps),
        ):
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")

        min_local = self.query_steps + self.n_cells * self.cell_steps
        if self.local_context_size < min_local:
            raise ValueError(
                f"local_context_size must be >= query_steps + n_cells * cell_steps "
                f"({min_local}), got {self.local_context_size}"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class SequenceItem:
    item_type: str
    text: str = ""
    cell_idx: int | None = None
    step_idx: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class LatentState:
    # z = observation latent [local_context_size, depth]
    z: torch.Tensor
    # h = persistent memory tokens [memory_steps, depth]; carried step-to-step by WM
    h: torch.Tensor
    z_mask: torch.Tensor
    h_mask: torch.Tensor
    global_state: torch.Tensor
    cells: torch.Tensor | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class LatentStep:
    prev_state: LatentState
    plan: torch.Tensor
    selected_cell: torch.Tensor
    selected_cell_idx: int
    result: torch.Tensor
    next_state: LatentState
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class LatentTrace:
    steps: list[LatentStep] = field(default_factory=list)
    final_state: LatentState
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class StateReconstruction:
    item_type_logits: torch.Tensor
    text_token_logits: torch.Tensor          # [..., n_groups, M, V] — BERT-MLM logits
    mask_logits: torch.Tensor | None = None
    cell_reco: torch.Tensor | None = None
    metadata: dict = field(default_factory=dict)


class LatentSpace(nn.Module):
    @property
    def spec(self) -> LatentSpec:
        raise NotImplementedError

    def initial_memory(self) -> torch.Tensor:
        # h_0 — learnable, returned at the start of each rollout (broadcast-free)
        raise NotImplementedError

    def encode_state(self, state: State, plan_text: str | None = None) -> LatentState:
        raise NotImplementedError

    def encode_cell(self, cell_idx: int) -> torch.Tensor:
        # one_hot(cell_idx) → Linear(C, D) → [1, D]; identifies which cell was chosen
        raise NotImplementedError

    def encode_plan_text(self, plan_text: str) -> torch.Tensor:
        # bare plan_text → [plan_steps, D] for rollout-time neural actor
        raise NotImplementedError

    def encode_step(self, step: StepTrace) -> LatentStep:
        raise NotImplementedError

    def encode_trace(self, trace: EpisodeTrace) -> LatentTrace:
        raise NotImplementedError

    def reconstruct_state(self, latent: LatentState) -> StateReconstruction:
        raise NotImplementedError

    def reconstruction_loss(
        self,
        reconstruction: StateReconstruction,
        target: State,
        plan_text: str | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError