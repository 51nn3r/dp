from dataclasses import dataclass, field

from dreamer.env import State


@dataclass(frozen=True, slots=True, kw_only=True)
class StepTrace:
    prev_state: State

    plan_text: str
    plan_token_ids: object | None = None
    plan_topk_ids: object | None = None
    plan_topk_probs: object | None = None
    plan_topk_logits: object | None = None

    selected_cell_idx: int
    actor_logits: object | None = None
    actor_probs: object | None = None

    result_text: str
    result_token_ids: object | None = None
    result_topk_ids: object | None = None
    result_topk_probs: object | None = None
    result_topk_logits: object | None = None

    next_state: State
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class EpisodeTrace:
    query: str
    steps: list[StepTrace] = field(default_factory=list)
    final_state: State
    final_answer: str | None = None
    final_score: float | None = None
    phi: object | None = None
    metadata: dict = field(default_factory=dict)

    def with_phi(self, phi: object) -> "EpisodeTrace":
        return EpisodeTrace(
            query=self.query,
            steps=self.steps,
            final_state=self.final_state,
            final_answer=self.final_answer,
            final_score=self.final_score,
            phi=phi,
            metadata=self.metadata,
        )