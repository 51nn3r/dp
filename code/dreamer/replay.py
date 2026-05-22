import random
from collections import deque
from dataclasses import dataclass, field

from torch.nn import functional as F

from dreamer.actor import LatentCellSelector
from dreamer.latent.base import LatentSpace, LatentStep, LatentTrace
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.traces import EpisodeTrace
from nn.providers.local.local_qa_model import LocalQAModel
from nn.schemas.generation import GenerationRequest


class ReplayBuffer:
    def __init__(self, capacity: int, rng: random.Random | None = None):
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")

        self._buffer: deque[EpisodeTrace] = deque(maxlen=capacity)
        self._rng = rng if rng is not None else random.Random()

    def add(self, trace: EpisodeTrace) -> None:
        self._buffer.append(trace)

    def sample(self, batch_size: int) -> list[EpisodeTrace]:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if batch_size > len(self._buffer):
            raise ValueError(
                f"requested {batch_size} traces but buffer holds {len(self._buffer)}"
            )

        return self._rng.sample(list(self._buffer), batch_size)

    def __len__(self) -> int:
        return len(self._buffer)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplayBatch:
    traces: list[EpisodeTrace]
    latent_traces: list[LatentTrace] | None = None

    plan_logits: object | None = None
    plan_topk_ids: object | None = None
    plan_topk_probs: object | None = None

    actor_logits: object | None = None
    actor_probs: object | None = None

    result_logits: object | None = None
    result_topk_ids: object | None = None
    result_topk_probs: object | None = None

    metadata: dict = field(default_factory=dict)


class TraceReplayer:
    def __init__(
        self,
        planner_qa_model: LocalQAModel,
        result_qa_model: LocalQAModel,
        cell_selector: LatentCellSelector,
        planner_prompt_builder: PlannerPromptBuilder,
        result_prompt_builder: ResultPromptBuilder,
        latent_space: LatentSpace,
        max_new_tokens: int = 64,
        top_k: int = 20,
    ):
        self.planner_qa_model = planner_qa_model
        self.result_qa_model = result_qa_model
        self.cell_selector = cell_selector
        self.planner_prompt_builder = planner_prompt_builder
        self.result_prompt_builder = result_prompt_builder
        self.latent_space = latent_space
        self.max_new_tokens = max_new_tokens
        self.top_k = top_k

    def replay(self, traces: list[EpisodeTrace]) -> ReplayBatch:
        latent_traces = [self.latent_space.encode_trace(t) for t in traces]

        plan_logits: list[list] = []
        plan_topk_ids: list[list] = []
        plan_topk_probs: list[list] = []
        actor_logits: list[list] = []
        actor_probs: list[list] = []
        result_logits: list[list] = []
        result_topk_ids: list[list] = []
        result_topk_probs: list[list] = []

        for trace, latent_trace in zip(traces, latent_traces):
            (
                tp_lgts,
                tp_ids,
                tp_pbs,
                ta_lgts,
                ta_pbs,
                tr_lgts,
                tr_ids,
                tr_pbs,
            ) = self._replay_trace(trace, latent_trace)
            plan_logits.append(tp_lgts)
            plan_topk_ids.append(tp_ids)
            plan_topk_probs.append(tp_pbs)
            actor_logits.append(ta_lgts)
            actor_probs.append(ta_pbs)
            result_logits.append(tr_lgts)
            result_topk_ids.append(tr_ids)
            result_topk_probs.append(tr_pbs)

        return ReplayBatch(
            traces=traces,
            latent_traces=latent_traces,
            plan_logits=plan_logits,
            plan_topk_ids=plan_topk_ids,
            plan_topk_probs=plan_topk_probs,
            actor_logits=actor_logits,
            actor_probs=actor_probs,
            result_logits=result_logits,
            result_topk_ids=result_topk_ids,
            result_topk_probs=result_topk_probs,
        )

    def _replay_trace(self, trace: EpisodeTrace, latent_trace: LatentTrace):
        plan_logits: list = []
        plan_topk_ids: list = []
        plan_topk_probs: list = []
        actor_logits: list = []
        actor_probs: list = []
        result_logits: list = []
        result_topk_ids: list = []
        result_topk_probs: list = []

        for trace_step, latent_step in zip(trace.steps, latent_trace.steps):
            plan_gen = self.planner_qa_model.generate(self._generation_request(
                self.planner_prompt_builder.build(trace_step.prev_state)
            ))
            plan_logits.append(plan_gen.logits)
            plan_topk_ids.append(plan_gen.topk_ids)
            plan_topk_probs.append(plan_gen.topk_probs)

            actor_l, actor_p = self._replay_actor(latent_step)
            actor_logits.append(actor_l)
            actor_probs.append(actor_p)

            result_gen = self.result_qa_model.generate(self._generation_request(
                self.result_prompt_builder.build(
                    trace_step.prev_state,
                    trace_step.plan_text,
                    trace_step.selected_cell_idx,
                )
            ))
            result_logits.append(result_gen.logits)
            result_topk_ids.append(result_gen.topk_ids)
            result_topk_probs.append(result_gen.topk_probs)

        return (
            plan_logits,
            plan_topk_ids,
            plan_topk_probs,
            actor_logits,
            actor_probs,
            result_logits,
            result_topk_ids,
            result_topk_probs,
        )

    def _replay_actor(self, latent_step: LatentStep):
        logits = self.cell_selector(latent_step.prev_state, latent_step.plan)
        probs = F.softmax(logits, dim=-1)

        return logits, probs

    def _generation_request(self, prompt: str) -> GenerationRequest:
        return GenerationRequest(
            prompt=prompt,
            max_new_tokens=self.max_new_tokens,
            top_k=self.top_k,
            return_logits=True,
            return_topk=True,
        )