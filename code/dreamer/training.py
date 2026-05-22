import torch
from torch.nn import functional as F

from dreamer.latent.base import LatentSpace, LatentState, LatentStep, LatentTrace
from dreamer.llm_training import LLMTraceGradientTrainer
from dreamer.model_factory import DreamerComponents
from dreamer.objectives import DreamerLosses
from dreamer.replay import ReplayBatch, ReplayBuffer, TraceReplayer
from dreamer.rollout import DreamerRolloutRunner
from dreamer.scoring import Scorer
from dreamer.shapley_targets import ShapleyTargetBuilder
from dreamer.traces import EpisodeTrace
from dreamer.world_model import WorldModel


def _detach_state(state: LatentState) -> LatentState:
    return LatentState(
        z=state.z.detach(),
        h=state.h.detach(),
        z_mask=state.z_mask,
        h_mask=state.h_mask,
        global_state=state.global_state.detach(),
        cells=state.cells.detach() if state.cells is not None else None,
        metadata=state.metadata,
    )


def _detach_step(step: LatentStep) -> LatentStep:
    return LatentStep(
        prev_state=_detach_state(step.prev_state),
        plan=step.plan.detach(),
        selected_cell=step.selected_cell.detach(),
        selected_cell_idx=step.selected_cell_idx,
        result=step.result.detach(),
        h=step.h.detach(),
        h_mask=step.h_mask,
        next_state=_detach_state(step.next_state),
        metadata=step.metadata,
    )


def _detach_trace(trace: LatentTrace) -> LatentTrace:
    return LatentTrace(
        final_state=_detach_state(trace.final_state),
        steps=[_detach_step(s) for s in trace.steps],
        metadata=trace.metadata,
    )


class WorldModelTrainer:
    def __init__(
        self,
        world_model: WorldModel,
        latent_space: LatentSpace,
        losses: DreamerLosses,
        optimizer: torch.optim.Optimizer,
    ):
        self.world_model = world_model
        self.latent_space = latent_space
        self.losses = losses
        self.optimizer = optimizer

    def train_step(self, batch: ReplayBatch) -> dict:
        if batch.latent_traces is None:
            raise ValueError("WorldModelTrainer requires ReplayBatch.latent_traces")

        recon_losses: list[torch.Tensor] = []
        z_losses: list[torch.Tensor] = []
        reward_losses: list[torch.Tensor] = []
        continue_losses: list[torch.Tensor] = []

        for trace, latent_trace in zip(batch.traces, batch.latent_traces):
            n_steps = len(latent_trace.steps)
            for step_idx, (trace_step, latent_step) in enumerate(
                zip(trace.steps, latent_trace.steps),
            ):
                next_pred, reward_pred, continue_logit_pred = self.world_model(
                    latent_step.prev_state,
                    latent_step.selected_cell,
                    latent_step.plan,
                    latent_step.result,
                )
                z_losses.append(F.mse_loss(next_pred.z, latent_step.next_state.z.detach()))

                reward_target = self._reward_target(trace, step_idx, n_steps, reward_pred)
                reward_losses.append(F.mse_loss(reward_pred, reward_target))

                continue_target = self._continue_target(
                    trace_step.next_state.done, continue_logit_pred,
                )
                continue_losses.append(F.binary_cross_entropy_with_logits(
                    continue_logit_pred, continue_target,
                ))

                recon = self.latent_space.reconstruct_state(latent_step.prev_state)
                recon_losses.append(self.latent_space.reconstruction_loss(recon, trace_step.prev_state))

            recon_final = self.latent_space.reconstruct_state(latent_trace.final_state)
            recon_losses.append(self.latent_space.reconstruction_loss(recon_final, trace.final_state))

        if not z_losses:
            return {"skipped": True}

        recon_loss = torch.stack(recon_losses).mean()
        z_loss = torch.stack(z_losses).mean()
        reward_loss = torch.stack(reward_losses).mean()
        continue_loss = torch.stack(continue_losses).mean()

        total = self.losses.compute_total_loss(
            reconstruction_loss=recon_loss,
            world_model_loss=z_loss,
            reward_loss=reward_loss,
            continue_loss=continue_loss,
        )

        self.optimizer.zero_grad()
        total.backward()
        self.optimizer.step()

        return {
            "total_loss": float(total.detach().item()),
            "recon_loss": float(recon_loss.detach().item()),
            "z_loss": float(z_loss.detach().item()),
            "reward_loss": float(reward_loss.detach().item()),
            "continue_loss": float(continue_loss.detach().item()),
        }

    @staticmethod
    def _reward_target(
        trace: EpisodeTrace,
        step_idx: int,
        n_steps: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        is_last = step_idx == n_steps - 1
        value = trace.final_score if (is_last and trace.final_score is not None) else 0.0

        return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)

    @staticmethod
    def _continue_target(done: bool, reference: torch.Tensor) -> torch.Tensor:
        value = 0.0 if done else 1.0

        return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)


class ActorCriticTrainer:
    def __init__(
        self,
        components: DreamerComponents,
        losses: DreamerLosses,
        target_builder: ShapleyTargetBuilder,
        optimizer: torch.optim.Optimizer,
    ):
        self.components = components
        self.losses = losses
        self.target_builder = target_builder
        self.optimizer = optimizer

    def train_step(self, batch: ReplayBatch) -> dict:
        if batch.latent_traces is None:
            raise ValueError("ActorCriticTrainer requires ReplayBatch.latent_traces")

        value_losses: list[torch.Tensor] = []
        actor_losses: list[torch.Tensor] = []
        entropy_losses: list[torch.Tensor] = []
        omi_losses: list[torch.Tensor] = []

        for trace, latent_trace in zip(batch.traces, batch.latent_traces):
            if not latent_trace.steps:
                continue

            latent_trace = _detach_trace(latent_trace)
            targets = self.target_builder.build(trace)

            for step_idx, latent_step in enumerate(latent_trace.steps):
                value_pred = self.components.value_critic(latent_step.prev_state)
                value_target = targets.step_values[step_idx].to(
                    dtype=value_pred.dtype, device=value_pred.device,
                )
                value_losses.append(F.mse_loss(value_pred, value_target))

                logits = self.components.actor.cell_selector(
                    latent_step.prev_state, latent_step.plan,
                )
                log_probs = F.log_softmax(logits, dim=-1)
                chosen_log_prob = log_probs[latent_step.selected_cell_idx]
                advantage = targets.step_values[step_idx].to(
                    dtype=chosen_log_prob.dtype, device=chosen_log_prob.device,
                ).detach()
                actor_losses.append(-chosen_log_prob * advantage)

                probs = F.softmax(logits, dim=-1)
                entropy = -(probs * log_probs).sum()
                entropy_losses.append(entropy)

                omi_input = self.components.omi_composer.compose(
                    plan_embedding=latent_step.plan,
                    selected_cell=latent_step.selected_cell,
                    result_embedding=latent_step.result,
                    latent_context=latent_step.prev_state.global_state,
                )
                omi_pred = self.components.omi_critic(omi_input)
                omi_target = targets.step_values[step_idx].to(
                    dtype=omi_pred.dtype, device=omi_pred.device,
                )
                omi_losses.append(F.mse_loss(omi_pred, omi_target))

        if not value_losses:
            return {"skipped": True}

        value_loss = torch.stack(value_losses).mean()
        actor_loss = torch.stack(actor_losses).mean()
        entropy_loss = torch.stack(entropy_losses).mean()
        omi_loss = torch.stack(omi_losses).mean()

        total = self.losses.compute_total_loss(
            value_loss=value_loss,
            actor_loss=actor_loss,
            entropy_loss=entropy_loss,
            omi_loss=omi_loss,
        )

        self.optimizer.zero_grad()
        total.backward()
        self.optimizer.step()

        return {
            "total_loss": float(total.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "actor_loss": float(actor_loss.detach().item()),
            "entropy_loss": float(entropy_loss.detach().item()),
            "omi_loss": float(omi_loss.detach().item()),
        }


class DreamerTrainer:
    def __init__(
        self,
        rollout_runner: DreamerRolloutRunner,
        replay_buffer: ReplayBuffer,
        trace_replayer: TraceReplayer,
        components: DreamerComponents,
        scorer: Scorer,
        target_builder: ShapleyTargetBuilder,
        losses: DreamerLosses,
        world_model_trainer: WorldModelTrainer,
        actor_critic_trainer: ActorCriticTrainer,
        batch_size: int = 8,
        llm_trace_trainer: LLMTraceGradientTrainer | None = None,
    ):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.rollout_runner = rollout_runner
        self.replay_buffer = replay_buffer
        self.trace_replayer = trace_replayer
        self.components = components
        self.scorer = scorer
        self.target_builder = target_builder
        self.losses = losses
        self.world_model_trainer = world_model_trainer
        self.actor_critic_trainer = actor_critic_trainer
        self.llm_trace_trainer = llm_trace_trainer
        self.batch_size = batch_size

    def train_step(self, query: str) -> dict:
        trace = self.rollout_runner.run(query)
        self.replay_buffer.add(trace)

        metrics: dict = {"rollout_score": trace.final_score}

        if len(self.replay_buffer) < self.batch_size:
            metrics["skipped"] = True
            return metrics

        traces = self.replay_buffer.sample(self.batch_size)
        batch = self.trace_replayer.replay(traces)

        metrics["world_model"] = self.world_model_trainer.train_step(batch)
        metrics["actor_critic"] = self.actor_critic_trainer.train_step(batch)

        if self.llm_trace_trainer is not None:
            metrics["llm"] = self.llm_trace_trainer.train_step(
                traces=batch.traces,
                latent_traces=batch.latent_traces,
            )

        return metrics
