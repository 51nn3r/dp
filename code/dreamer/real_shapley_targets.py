import math

import torch

from dreamer.action_scenario_executor import SequentialActionScenarioExecutor
from dreamer.traces import EpisodeTrace
from settings import PHI_PENALTY_COEF, PHI_PENALTY_LOG_OFFSET
from shapley.computor import AbstractShapleyComputor


class RealCounterfactualShapleyTargetBuilder:
    """Glue between a ShapleyComputor and a scenario executor.

    Given a real trace, builds counterfactual scenarios, executes them on a
    copy of the env, and returns the resulting per-step Shapley contributions.
    """

    def __init__(
        self,
        computor: AbstractShapleyComputor,
        executor: SequentialActionScenarioExecutor,
    ):
        self.computor = computor
        self.executor = executor

    def build(self, trace: EpisodeTrace) -> torch.Tensor:
        steps = list(range(len(trace.steps)))
        if not steps:
            return torch.zeros(0, dtype=self.computor._config.dtype)

        scenarios = self.computor.create_scenarios(steps)
        scores = self.executor.execute(trace.query, scenarios)
        phi = self.computor.compute_shapley(steps, scores)
        self.computor.clear_cache()

        # per-trace step penalty: subtract small constant from every phi
        max_v = max(scores.values()) if scores else 0.0
        penalty = PHI_PENALTY_COEF * max_v / math.log(len(steps) + PHI_PENALTY_LOG_OFFSET)

        return phi - penalty
