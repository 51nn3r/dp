from contextlib import contextmanager

import torch
from torch import nn

from dreamer.latent.base import LatentTrace
from dreamer.llm_actor import LLMTopKPlanGenerator, LLMTopKResultGenerator
from dreamer.omi_critic import OMICritic, OMIInputComposer
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.traces import EpisodeTrace


@contextmanager
def _frozen_params(module: nn.Module):
    prev = [p.requires_grad for p in module.parameters()]
    for p in module.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, req in zip(module.parameters(), prev):
            p.requires_grad_(req)


class LLMTraceGradientTrainer:
    def __init__(
        self,
        plan_generator: LLMTopKPlanGenerator,
        result_generator: LLMTopKResultGenerator,
        omi_critic: OMICritic,
        omi_composer: OMIInputComposer,
        planner_prompt_builder: PlannerPromptBuilder,
        result_prompt_builder: ResultPromptBuilder,
        optimizer: torch.optim.Optimizer,
        ce_weight: float = 1.0,
        omi_weight: float = 1.0,
    ):
        if ce_weight < 0:
            raise ValueError(f"ce_weight must be >= 0, got {ce_weight}")
        if omi_weight < 0:
            raise ValueError(f"omi_weight must be >= 0, got {omi_weight}")

        self.plan_generator = plan_generator
        self.result_generator = result_generator
        self.omi_critic = omi_critic
        self.omi_composer = omi_composer
        self.planner_prompt_builder = planner_prompt_builder
        self.result_prompt_builder = result_prompt_builder
        self.optimizer = optimizer
        self.ce_weight = ce_weight
        self.omi_weight = omi_weight

    def train_step(
        self,
        traces: list[EpisodeTrace],
        latent_traces: list[LatentTrace],
    ) -> dict:
        if len(traces) != len(latent_traces):
            raise ValueError(
                f"traces and latent_traces must have the same length, "
                f"got {len(traces)} and {len(latent_traces)}"
            )

        ce_losses: list[torch.Tensor] = []
        omi_scores: list[torch.Tensor] = []

        for trace, latent_trace in zip(traces, latent_traces):
            for trace_step, latent_step in zip(trace.steps, latent_trace.steps):
                planner_prompt = self.planner_prompt_builder.build(trace_step.prev_state)
                plan_out = self.plan_generator(planner_prompt, trace_step.plan_text)

                result_prompt = self.result_prompt_builder.build(
                    trace_step.prev_state,
                    trace_step.plan_text,
                    trace_step.selected_cell_idx,
                )
                result_out = self.result_generator(result_prompt, trace_step.result_text)

                selected_cell = latent_step.selected_cell.detach()
                latent_context = latent_step.prev_state.global_state.detach()
                omi_input = self.omi_composer.compose(
                    plan_embedding=plan_out.latent,
                    selected_cell=selected_cell,
                    result_embedding=result_out.latent,
                    latent_context=latent_context,
                )

                with _frozen_params(self.omi_critic):
                    omi_score = self.omi_critic(omi_input)

                ce_losses.append(plan_out.ce_loss + result_out.ce_loss)
                omi_scores.append(omi_score)

        if not ce_losses:
            return {"skipped": True}

        ce_loss = torch.stack(ce_losses).mean()
        omi_score = torch.stack(omi_scores).mean()
        total = self.ce_weight * ce_loss - self.omi_weight * omi_score

        self.optimizer.zero_grad()
        total.backward()
        self.optimizer.step()

        return {
            "total_loss": float(total.detach().item()),
            "ce_loss": float(ce_loss.detach().item()),
            "omi_score": float(omi_score.detach().item()),
        }