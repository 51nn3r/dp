from collections.abc import Callable

import torch

from dreamer.latent.base import LatentSpace, LatentState
from dreamer.scoring import Scorer
from dreamer.traces import CriticTargets, EpisodeTrace
from dreamer.world_model import WorldModel


ShapleyEstimator = Callable[[Callable[[tuple[int, ...]], float], int], dict[int, float]]


class StepValueFunction:
    def __init__(
        self,
        trace: EpisodeTrace,
        latent_space: LatentSpace,
        world_model: WorldModel,
        scorer: Scorer,
    ):
        self.trace = trace
        self.latent_space = latent_space
        self.world_model = world_model
        self.scorer = scorer

        with torch.no_grad():
            self.latent_trace = latent_space.encode_trace(trace)

    def __call__(self, coalition: tuple[int, ...]) -> float:
        coalition_set = set(coalition)
        latent = self._initial_state()

        with torch.no_grad():
            for t, step in enumerate(self.latent_trace.steps):
                action, plan, result = self._step_inputs(t, step, coalition_set)
                latent, _, _ = self.world_model(latent, action, plan, result)

            reward = self.world_model.reward_predictor(latent)

        return float(reward.item())

    def _initial_state(self) -> LatentState:
        if self.latent_trace.steps:
            return self.latent_trace.steps[0].prev_state

        return self.latent_trace.final_state

    def _step_inputs(self, t: int, step, coalition_set: set[int]):
        if t in coalition_set:
            return step.selected_cell, step.plan, step.result

        return (
            torch.zeros_like(step.selected_cell),
            torch.zeros_like(step.plan),
            torch.zeros_like(step.result),
        )


class ShapleyTargetBuilder:
    def __init__(
        self,
        latent_space: LatentSpace,
        world_model: WorldModel,
        scorer: Scorer,
        step_estimator: ShapleyEstimator,
    ):
        self.latent_space = latent_space
        self.world_model = world_model
        self.scorer = scorer
        self.step_estimator = step_estimator

    def build(self, trace: EpisodeTrace) -> CriticTargets:
        n = len(trace.steps)
        device = next(self.world_model.parameters()).device

        if n == 0:
            return CriticTargets(
                step_values=torch.zeros(0, dtype=torch.float32, device=device),
            )

        step_v = StepValueFunction(trace, self.latent_space, self.world_model, self.scorer)
        phi_step = self.step_estimator(step_v, n)
        step_values = torch.tensor(
            [phi_step.get(i, 0.0) for i in range(n)],
            dtype=torch.float32,
            device=device,
        )

        return CriticTargets(step_values=step_values)