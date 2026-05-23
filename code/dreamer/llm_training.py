from contextlib import contextmanager

import torch
from torch import nn

from dreamer.latent.base import LatentSpace, LatentTrace
from dreamer.llm_actor import LLMTopKPlanGenerator, LLMTopKResultGenerator
from dreamer.omi_critic import OMICritic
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
    """LLM/XGBLoRA training: L = ce·CE − omi·OMI(state, plan_soft, cell, result_soft).

    OMI is frozen but its forward stays differentiable so gradient flows from
    omi_score back through SoftTokenLatentProjector into LLM/XGBLoRA parameters.
    """

    def __init__(
        self,
        plan_generator: LLMTopKPlanGenerator,
        result_generator: LLMTopKResultGenerator,
        omi_critic: OMICritic,
        latent_space: LatentSpace,
        planner_prompt_builder: PlannerPromptBuilder,
        result_prompt_builder: ResultPromptBuilder,
        optimizer: torch.optim.Optimizer,
        ce_weight: float = 1.0,
        omi_weight: float = 1.0,
        grad_clip_norm: float = 1.0,
    ):
        if ce_weight < 0:
            raise ValueError(f"ce_weight must be >= 0, got {ce_weight}")

        if omi_weight < 0:
            raise ValueError(f"omi_weight must be >= 0, got {omi_weight}")

        if grad_clip_norm <= 0:
            raise ValueError(f"grad_clip_norm must be > 0, got {grad_clip_norm}")

        self.plan_generator = plan_generator
        self.result_generator = result_generator
        self.omi_critic = omi_critic
        self.latent_space = latent_space
        self.planner_prompt_builder = planner_prompt_builder
        self.result_prompt_builder = result_prompt_builder
        self.optimizer = optimizer
        self.ce_weight = ce_weight
        self.omi_weight = omi_weight
        self.grad_clip_norm = grad_clip_norm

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

        n_micro = sum(len(t.steps) for t in traces)
        if n_micro == 0:
            return {"skipped": True}

        self.optimizer.zero_grad()
        ce_sum = 0.0
        omi_sum = 0.0

        # gradient accumulation per micro-step → peak activations = 1 LLM fwd+bwd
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
                cell_latent = self.latent_space.encode_cell(trace_step.selected_cell_idx)
                state = _detach_state(latent_step.prev_state)

                with _frozen_params(self.omi_critic):
                    omi_score = self.omi_critic(state, plan_out.latent, cell_latent, result_out.latent)

                ce = plan_out.ce_loss + result_out.ce_loss
                loss = (self.ce_weight * ce - self.omi_weight * omi_score) / n_micro
                if not torch.isfinite(loss).all():
                    raise RuntimeError(
                        f"non-finite LLM loss at trace={trace.query!r} step={trace_step.prev_state.step_idx}: "
                        f"plan_ce={float(plan_out.ce_loss)} result_ce={float(result_out.ce_loss)} "
                        f"omi_score={float(omi_score)}"
                    )

                loss.backward()

                ce_sum += float(ce.detach().item())
                omi_sum += float(omi_score.detach().item())

        trainable = [p for group in self.optimizer.param_groups for p in group['params']]
        clipped_norm = float(torch.nn.utils.clip_grad_norm_(trainable, self.grad_clip_norm))
        # also detect inf/NaN in grads BEFORE step — clip with non-finite norm silently corrupts weights
        for i, p in enumerate(trainable):
            if p.grad is not None and not torch.isfinite(p.grad).all():
                n_nan = int(torch.isnan(p.grad).sum().item())
                n_inf = int(torch.isinf(p.grad).sum().item())
                raise RuntimeError(
                    f"non-finite LLM gradient on param idx={i} (shape={tuple(p.shape)}): "
                    f"{n_nan} NaN, {n_inf} Inf out of {p.grad.numel()} elements; clipped_norm={clipped_norm}"
                )

        self.optimizer.step()
        for i, p in enumerate(trainable):
            if not torch.isfinite(p).all():
                raise RuntimeError(
                    f"non-finite LLM params after optimizer.step() at idx={i}, shape={tuple(p.shape)}"
                )

        ce_mean = ce_sum / n_micro
        omi_mean = omi_sum / n_micro
        return {
            "total_loss": self.ce_weight * ce_mean - self.omi_weight * omi_mean,
            "ce_loss": ce_mean,
            "omi_score": omi_mean,
            "grad_norm": clipped_norm,
            "n_micro": n_micro,
        }


def _detach_state(state):
    # copy LatentState with all tensor fields detached
    from dreamer.latent.base import LatentState
    return LatentState(
        z=state.z.detach(),
        h=state.h.detach(),
        z_mask=state.z_mask,
        h_mask=state.h_mask,
        global_state=state.global_state.detach(),
        cells=state.cells.detach() if state.cells is not None else None,
        metadata=state.metadata,
    )