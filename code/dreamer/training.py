import random

import torch
from torch.nn import functional as F

from dreamer.action_scenario_executor import SequentialActionScenarioExecutor
from dreamer.actor import Actor
from dreamer.cli_logger import CLILogger
from dreamer.imagination import ImaginationRunner
from dreamer.latent.base import LatentSpace, LatentState
from dreamer.model_factory import DreamerComponents
from dreamer.objectives import DreamerLosses
from dreamer.omi_critic import OMICritic
from dreamer.real_shapley_targets import RealCounterfactualShapleyTargetBuilder
from dreamer.replay import ReplayBatch, ReplayBuffer, TraceReplayer
from dreamer.rollout import DreamerRolloutRunner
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


class WorldModelTrainer:
    """Trains transition + reward + continue + reconstructor (teacher forcing).

    Reward target per step = phi[t] from Shapley. Sparse fall-back (terminal
    final_score on the last step) is used only when trace.phi is None.
    """

    def __init__(
        self,
        world_model: WorldModel,
        latent_space: LatentSpace,
        losses: DreamerLosses,
        optimizer: torch.optim.Optimizer,
        grad_clip_norm: float = 1.0,
    ):
        self.world_model = world_model
        self.latent_space = latent_space
        self.losses = losses
        self.optimizer = optimizer
        self.grad_clip_norm = grad_clip_norm

    def train_step(self, batch: ReplayBatch) -> dict:
        if not batch.latent_traces:
            return {"skipped": True}

        z_losses: list[torch.Tensor] = []
        reward_losses: list[torch.Tensor] = []
        continue_losses: list[torch.Tensor] = []
        recon_losses: list[torch.Tensor] = []

        for trace, latent_trace in zip(batch.traces, batch.latent_traces):
            if not latent_trace.steps:
                continue

            phi = trace.phi  # may be None → falls back to terminal sparse reward
            for step_idx, (trace_step, latent_step) in enumerate(
                zip(trace.steps, latent_trace.steps),
            ):
                # teacher forcing: WM sees real prev_state and real action latents
                next_state_pred, reward_pred, continue_logit_pred = self.world_model(
                    latent_step.prev_state,
                    latent_step.plan,
                    latent_step.selected_cell,
                    latent_step.result,
                )
                z_losses.append(F.mse_loss(
                    next_state_pred.z, latent_step.next_state.z.detach(),
                ))
                reward_target = self._reward_target(
                    phi, step_idx, trace, len(latent_trace.steps), reward_pred,
                )
                reward_losses.append(F.mse_loss(reward_pred, reward_target))
                continue_target = self._continue_target(
                    trace_step.next_state.done, continue_logit_pred,
                )
                continue_losses.append(F.binary_cross_entropy_with_logits(
                    continue_logit_pred, continue_target,
                ))
                recon = self.latent_space.reconstruct_state(latent_step.prev_state)
                recon_losses.append(
                    self.latent_space.reconstruction_loss(recon, trace_step.prev_state)
                )
            # also anchor the final_state through reconstruction
            recon_final = self.latent_space.reconstruct_state(latent_trace.final_state)
            recon_losses.append(
                self.latent_space.reconstruction_loss(recon_final, trace.final_state)
            )

        if not z_losses:
            return {"skipped": True}

        z_loss = torch.stack(z_losses).mean()
        reward_loss = torch.stack(reward_losses).mean()
        continue_loss = torch.stack(continue_losses).mean()
        recon_loss = torch.stack(recon_losses).mean()
        total = self.losses.compute_total_loss(
            world_model_loss=z_loss,
            reward_loss=reward_loss,
            continue_loss=continue_loss,
            reconstruction_loss=recon_loss,
        )

        self.optimizer.zero_grad()
        total.backward()
        # clip — recon over raw LLM embeddings can spike loss into the millions
        trainable = [p for group in self.optimizer.param_groups for p in group['params']]
        clipped_norm = float(torch.nn.utils.clip_grad_norm_(trainable, self.grad_clip_norm))
        self.optimizer.step()

        return {
            "total_loss": float(total.detach().item()),
            "grad_norm": clipped_norm,
            "z_loss": float(z_loss.detach().item()),
            "reward_loss": float(reward_loss.detach().item()),
            "continue_loss": float(continue_loss.detach().item()),
            "recon_loss": float(recon_loss.detach().item()),
        }

    @staticmethod
    def _reward_target(
        phi: object | None,
        step_idx: int,
        trace: EpisodeTrace,
        n_steps: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        # phi[t] if available (Shapley path); otherwise sparse terminal reward
        if isinstance(phi, torch.Tensor) and phi.numel() == n_steps:
            return phi[step_idx].to(dtype=reference.dtype, device=reference.device)

        is_last = step_idx == n_steps - 1
        value = trace.final_score if (is_last and trace.final_score is not None) else 0.0

        return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)

    @staticmethod
    def _continue_target(done: bool, reference: torch.Tensor) -> torch.Tensor:
        value = 0.0 if done else 1.0
        return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)


class ImaginationActorCriticTrainer:
    """Imagine H-step trajectories in latent space; train OMI + Actor.

    plan_latents and result_latents are taken from the real trace (frozen).
    Actor chooses cell each step; WM transitions and predicts reward.
    OMI is trained on MC discounted returns; Actor uses REINFORCE w/ OMI baseline.
    """

    def __init__(
        self,
        components: DreamerComponents,
        runner: ImaginationRunner,
        losses: DreamerLosses,
        actor_optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer,
        horizon: int = 4,
        gamma: float = 0.95,
        starts_per_batch: int = 16,
        rng: random.Random | None = None,
    ):
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

        if starts_per_batch < 1:
            raise ValueError(f"starts_per_batch must be >= 1, got {starts_per_batch}")

        self.components = components
        self.runner = runner
        self.losses = losses
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.horizon = horizon
        self.gamma = gamma
        self.starts_per_batch = starts_per_batch
        self._rng = rng if rng is not None else random.Random()

    def train_step(self, batch: ReplayBatch) -> dict:
        # sample (trace_idx, step_idx) starts that have enough future plan/result latents
        starts = self._sample_starts(batch)
        if not starts:
            return {"skipped": True}

        actor: Actor = self.components.actor
        omi: OMICritic = self.components.omi_critic

        omi_losses: list[torch.Tensor] = []
        actor_terms: list[torch.Tensor] = []
        entropy_terms: list[torch.Tensor] = []
        for trace_idx, step_idx, h_effective in starts:
            latent_trace = batch.latent_traces[trace_idx]
            start_state = _detach_state(latent_trace.steps[step_idx].prev_state)
            # frozen plan/result from the real trace, detached from any prior graph
            plan_latents = [
                latent_trace.steps[step_idx + h].plan.detach()
                for h in range(h_effective)
            ]
            result_latents = [
                latent_trace.steps[step_idx + h].result.detach()
                for h in range(h_effective)
            ]
            traj = self.runner.imagine(
                start_state=start_state,
                plan_latents=plan_latents,
                result_latents=result_latents,
                actor=actor,
                horizon=h_effective,
                sample=True,
            )
            rewards = [s.reward.detach() for s in traj.steps]
            returns = self._mc_returns(rewards, self.gamma)

            # OMI loss — predict G_t from (state, plan, cell, result)
            for t, s in enumerate(traj.steps):
                v_hat = omi(s.state, s.plan, s.cell_latent, s.result)
                omi_losses.append(F.mse_loss(v_hat, returns[t]))
            # actor loss — REINFORCE with OMI baseline
            for t, s in enumerate(traj.steps):
                with torch.no_grad():
                    baseline = omi(s.state, s.plan, s.cell_latent, s.result)

                advantage = (returns[t] - baseline).detach()
                log_probs = F.log_softmax(s.cell_logits, dim=-1)
                actor_terms.append(-log_probs[s.cell_idx] * advantage)
                probs = log_probs.exp()
                entropy_terms.append(-(probs * log_probs).sum())

        if not omi_losses:
            return {"skipped": True}

        omi_loss = torch.stack(omi_losses).mean()
        actor_loss = torch.stack(actor_terms).mean()
        entropy = torch.stack(entropy_terms).mean()

        # critic step
        self.critic_optimizer.zero_grad()
        critic_total = self.losses.compute_total_loss(omi_loss=omi_loss)
        critic_total.backward(retain_graph=True)
        self.critic_optimizer.step()

        # actor step
        self.actor_optimizer.zero_grad()
        actor_total = self.losses.compute_total_loss(
            actor_loss=actor_loss,
            entropy_loss=entropy,
        )
        actor_total.backward()
        self.actor_optimizer.step()

        return {
            "omi_loss": float(omi_loss.detach().item()),
            "actor_loss": float(actor_loss.detach().item()),
            "entropy": float(entropy.detach().item()),
        }

    def _sample_starts(self, batch: ReplayBatch) -> list[tuple[int, int, int]]:
        starts: list[tuple[int, int, int]] = []
        candidates: list[tuple[int, int, int]] = []
        for trace_idx, lt in enumerate(batch.latent_traces):
            n = len(lt.steps)
            for step_idx in range(n):
                h_effective = min(self.horizon, n - step_idx)
                if h_effective >= 1:
                    candidates.append((trace_idx, step_idx, h_effective))
        if not candidates:
            return starts

        k = min(self.starts_per_batch, len(candidates))
        return self._rng.sample(candidates, k)

    @staticmethod
    def _mc_returns(rewards: list[torch.Tensor], gamma: float) -> list[torch.Tensor]:
        returns: list[torch.Tensor] = []
        running = torch.zeros(())
        for r in reversed(rewards):
            running = r + gamma * running
            returns.append(running.clone())

        returns.reverse()
        return returns


class DreamerTrainer:
    """Top-level orchestrator: rollout → Shapley → encode → WM → AC → LLM (optional)."""

    def __init__(
        self,
        rollout_runner: DreamerRolloutRunner,
        replay_buffer: ReplayBuffer,
        trace_replayer: TraceReplayer,
        shapley_target_builder: RealCounterfactualShapleyTargetBuilder | None,
        world_model_trainer: WorldModelTrainer,
        actor_critic_trainer: ImaginationActorCriticTrainer,
        batch_size: int = 4,
        llm_trace_trainer=None,
        logger: CLILogger | None = None,
    ):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.rollout_runner = rollout_runner
        self.replay_buffer = replay_buffer
        self.trace_replayer = trace_replayer
        self.shapley_target_builder = shapley_target_builder
        self.world_model_trainer = world_model_trainer
        self.actor_critic_trainer = actor_critic_trainer
        self.llm_trace_trainer = llm_trace_trainer
        self.batch_size = batch_size
        self.logger = logger or CLILogger(enabled=False)

    def train_step(self, query: str) -> dict:
        # legacy single-query API: 1 rollout + 1 training pass
        trace = self.rollout_runner.run(query)
        return self.train_on_batch([trace])

    def train_on_batch(self, new_traces: list) -> dict:
        # rollout split from training: caller can push N parallel rollouts per tick
        for t in new_traces:
            self.replay_buffer.add(t)

        # report the last rollout score in metrics so the loop still sees it
        last_score = new_traces[-1].final_score if new_traces else None
        metrics: dict = {"rollout_score": last_score, "n_new_traces": len(new_traces)}
        if len(self.replay_buffer) < self.batch_size:
            metrics["skipped"] = True
            return metrics

        traces = self.replay_buffer.sample(self.batch_size)
        if self.shapley_target_builder is None:
            annotated = traces
        else:
            with self.logger.task(f'shapley phi (n_traces={len(traces)})'):
                annotated = [t.with_phi(self.shapley_target_builder.build(t)) for t in traces]

        with self.logger.task('encode latent'):
            batch = self.trace_replayer.encode(annotated)

        with self.logger.task('WM train'):
            metrics["world_model"] = self.world_model_trainer.train_step(batch)

        with self.logger.task('AC train (imagination)'):
            metrics["actor_critic"] = self.actor_critic_trainer.train_step(batch)

        if self.llm_trace_trainer is not None:
            n_micro = sum(len(t.steps) for t in batch.traces)
            with self.logger.task(f'LLM train (n_micro={n_micro})'):
                metrics["llm"] = self.llm_trace_trainer.train_step(
                    traces=batch.traces, latent_traces=batch.latent_traces,
                )

        return metrics