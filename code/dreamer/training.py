import math
import random

import torch
from torch.nn import functional as F

from settings import PHASE_EPOCHS_FORMULA_A, PHASE_EPOCHS_FORMULA_B, PHASE_EPOCHS_MAX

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


def _assert_finite_params(phase: str, named_params) -> None:
    # raise on first non-finite param so we catch the exact moment NaN/Inf appears
    for name, p in named_params:
        if not torch.isfinite(p).all():
            n_nan = int(torch.isnan(p).sum().item())
            n_inf = int(torch.isinf(p).sum().item())
            raise RuntimeError(
                f"non-finite params after {phase}.optimizer.step(): "
                f"{name} has {n_nan} NaN, {n_inf} Inf out of {p.numel()} elements"
            )


def _assert_finite_loss(phase: str, total, components: dict) -> None:
    if not torch.isfinite(total).all():
        parts = {k: float(v.detach().item()) for k, v in components.items()}
        raise RuntimeError(f"non-finite loss in {phase}: total={float(total)}; parts={parts}")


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

        n_micro = sum(len(t.steps) for t in batch.latent_traces if t.steps)
        if n_micro == 0:
            return {"skipped": True}

        # one final-state recon per trace, on top of per-step recons
        n_recon = n_micro + sum(1 for t in batch.latent_traces if t.steps)

        self.optimizer.zero_grad()
        z_sum = 0.0
        reward_sum = 0.0
        continue_sum = 0.0
        recon_sum = 0.0

        # micro-backward per step → peak memory = 1 WM fwd+bwd
        for trace, latent_trace in zip(batch.traces, batch.latent_traces):
            if not latent_trace.steps:
                continue

            phi = trace.phi
            n_steps = len(latent_trace.steps)
            for step_idx, (trace_step, latent_step) in enumerate(
                zip(trace.steps, latent_trace.steps),
            ):
                next_state_pred, reward_pred, continue_logit_pred = self.world_model(
                    latent_step.prev_state,
                    latent_step.plan,
                    latent_step.selected_cell,
                    latent_step.result,
                )
                z_loss = F.mse_loss(next_state_pred.z, latent_step.next_state.z.detach())
                reward_target = self._reward_target(
                    phi, step_idx, trace, n_steps, reward_pred,
                )
                reward_loss = F.mse_loss(reward_pred, reward_target)
                continue_target = self._continue_target(
                    trace_step.next_state.done, continue_logit_pred,
                )
                continue_loss = F.binary_cross_entropy_with_logits(
                    continue_logit_pred, continue_target,
                )
                recon = self.latent_space.reconstruct_state(latent_step.prev_state)
                recon_loss = self.latent_space.reconstruction_loss(
                    recon, trace_step.prev_state, plan_text=trace_step.plan_text,
                )
                step_total = self.losses.compute_total_loss(
                    world_model_loss=z_loss,
                    reward_loss=reward_loss,
                    continue_loss=continue_loss,
                    reconstruction_loss=recon_loss,
                ) / n_micro
                _assert_finite_loss(
                    f"WM micro-step trace={trace.query!r} step_idx={step_idx}",
                    step_total,
                    {"z": z_loss, "reward": reward_loss, "continue": continue_loss, "recon": recon_loss},
                )
                step_total.backward()

                z_sum += float(z_loss.detach().item())
                reward_sum += float(reward_loss.detach().item())
                continue_sum += float(continue_loss.detach().item())
                recon_sum += float(recon_loss.detach().item())
            # anchor final state with its own recon micro-backward; no planner ever ran here
            recon_final = self.latent_space.reconstruct_state(latent_trace.final_state)
            recon_final_loss = self.latent_space.reconstruction_loss(
                recon_final, trace.final_state, plan_text=None,
            )
            final_total = self.losses.compute_total_loss(
                reconstruction_loss=recon_final_loss,
            ) / n_micro
            _assert_finite_loss(
                f"WM final-state recon trace={trace.query!r}",
                final_total,
                {"recon_final": recon_final_loss},
            )
            final_total.backward()
            recon_sum += float(recon_final_loss.detach().item())

        trainable = [p for group in self.optimizer.param_groups for p in group['params']]
        clipped_norm = float(torch.nn.utils.clip_grad_norm_(trainable, self.grad_clip_norm))
        self.optimizer.step()
        _assert_finite_params(
            "WM",
            list(self.world_model.named_parameters()) + [
                (f"latent_space.{n}", p) for n, p in self.latent_space.named_parameters()
            ],
        )

        z_mean = z_sum / n_micro
        reward_mean = reward_sum / n_micro
        continue_mean = continue_sum / n_micro
        recon_mean = recon_sum / max(n_recon, 1)
        return {
            "total_loss": z_mean + reward_mean + continue_mean + recon_mean,
            "grad_norm": clipped_norm,
            "z_loss": z_mean,
            "reward_loss": reward_mean,
            "continue_loss": continue_mean,
            "recon_loss": recon_mean,
            "n_micro": n_micro,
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
        _assert_finite_loss("AC critic", critic_total, {"omi": omi_loss})
        critic_total.backward(retain_graph=True)
        self.critic_optimizer.step()
        _assert_finite_params("AC critic", list(omi.named_parameters()))

        # actor step
        self.actor_optimizer.zero_grad()
        actor_total = self.losses.compute_total_loss(
            actor_loss=actor_loss,
            entropy_loss=entropy,
        )
        _assert_finite_loss("AC actor", actor_total, {"actor": actor_loss, "entropy": entropy})
        actor_total.backward()
        self.actor_optimizer.step()
        _assert_finite_params("AC actor", list(actor.named_parameters()))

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
    """Top-level orchestrator: fitted-iteration round = phi-annotate new rollouts,
    then run WM / AC / LLM trainers for `*_epochs_per_round` honest passes
    (shuffle the whole replay, iterate mini-batches, repeat).

    Sample + encode happens inside each inner loop iteration so encoder stays
    co-trained with WM (gradient through z reaches latent_space params).
    """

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
        wm_epochs_per_round: int = 1,
        ac_epochs_per_round: int = 1,
        llm_epochs_per_round: int = 1,
    ):
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        if wm_epochs_per_round < 0 or ac_epochs_per_round < 0 or llm_epochs_per_round < 0:
            raise ValueError("*_epochs_per_round must be >= 0")

        self.rollout_runner = rollout_runner
        self.replay_buffer = replay_buffer
        self.trace_replayer = trace_replayer
        self.shapley_target_builder = shapley_target_builder
        self.world_model_trainer = world_model_trainer
        self.actor_critic_trainer = actor_critic_trainer
        self.llm_trace_trainer = llm_trace_trainer
        self.batch_size = batch_size
        self.logger = logger or CLILogger(enabled=False)
        self.wm_epochs_per_round = wm_epochs_per_round
        self.ac_epochs_per_round = ac_epochs_per_round
        self.llm_epochs_per_round = llm_epochs_per_round
        self._round_counter = 0

    def train_step(self, query: str) -> dict:
        # legacy single-query API
        trace = self.rollout_runner.run(query)
        return self.train_round([trace])

    def train_round(self, new_traces: list) -> dict:
        # train on fresh traces only — drop stale phi from prior rounds
        self.replay_buffer.clear()
        annotated_new = self._annotate_with_phi(new_traces)
        for t in annotated_new:
            self.replay_buffer.add(t)

        round_idx = self._round_counter
        self._round_counter += 1
        wm_epochs = self._phase_epochs_for_round(round_idx, self.wm_epochs_per_round)
        ac_epochs = self._phase_epochs_for_round(round_idx, self.ac_epochs_per_round)
        metrics: dict = {
            "rollout_score": annotated_new[-1].final_score if annotated_new else None,
            "n_new_traces": len(annotated_new),
            "wm_epochs_scheduled": wm_epochs,
            "ac_epochs_scheduled": ac_epochs,
        }
        if len(self.replay_buffer) < self.batch_size:
            metrics["skipped"] = True
            return metrics

        if wm_epochs > 0:
            metrics["world_model"] = self._run_phase(
                "WM", wm_epochs, self._wm_step,
            )

        if ac_epochs > 0:
            metrics["actor_critic"] = self._run_phase(
                "AC", ac_epochs, self._ac_step,
            )

        if self.llm_epochs_per_round > 0 and self.llm_trace_trainer is not None:
            metrics["llm"] = self._run_phase(
                "LLM", self.llm_epochs_per_round, self._llm_step,
            )

        return metrics

    def _phase_epochs_for_round(self, round_idx: int, base: int) -> int:
        # warmup schedule: round 0 → MAX, then 1 + B/log(round_idx+1), capped at MAX
        # base <= 0 disables the phase regardless of schedule
        if base <= 0:
            return 0

        if round_idx <= 0:
            return PHASE_EPOCHS_MAX

        scheduled = PHASE_EPOCHS_FORMULA_A + PHASE_EPOCHS_FORMULA_B / math.log(round_idx + 1)

        return max(1, min(PHASE_EPOCHS_MAX, int(round(scheduled))))

    def _annotate_with_phi(self, traces: list) -> list:
        if not traces or self.shapley_target_builder is None:
            return list(traces)

        with self.logger.task(f'shapley phi (n_new={len(traces)})'):
            return [t.with_phi(self.shapley_target_builder.build(t)) for t in traces]

    def _run_phase(self, name: str, n_epochs: int, step_fn) -> dict:
        n_per_epoch = len(self.replay_buffer) // self.batch_size
        if n_per_epoch < 1:
            return {"skipped": True, "n_epochs": 0, "n_updates": 0}

        total = n_epochs * n_per_epoch
        accum: list = []
        with self.logger.task(f'{name} train (epochs={n_epochs}x{n_per_epoch})') as outer:
            update_i = 0
            for _ in range(n_epochs):
                for raw_batch in self.replay_buffer.iter_epoch(self.batch_size):
                    batch = self.trace_replayer.encode(raw_batch)
                    accum.append(step_fn(batch))
                    update_i += 1
                    tick = max(1, total // 10)
                    if update_i % tick == 0 or update_i == total:
                        outer.progress(update_i, total)

        out = _aggregate_phase_metrics(accum)
        out["n_epochs"] = n_epochs
        return out

    def _wm_step(self, batch):
        return self.world_model_trainer.train_step(batch)

    def _ac_step(self, batch):
        return self.actor_critic_trainer.train_step(batch)

    def _llm_step(self, batch):
        return self.llm_trace_trainer.train_step(
            traces=batch.traces, latent_traces=batch.latent_traces,
        )


def _aggregate_phase_metrics(per_step: list) -> dict:
    if not per_step:
        return {"skipped": True, "n_updates": 0}

    keys: set = set()
    for m in per_step:
        if isinstance(m, dict):
            keys.update(m.keys())

    out: dict = {"n_updates": len(per_step)}
    for k in keys:
        vals = [m.get(k) for m in per_step
                if isinstance(m, dict) and isinstance(m.get(k), (int, float))]
        if vals:
            out[k] = sum(vals) / len(vals)

    return out