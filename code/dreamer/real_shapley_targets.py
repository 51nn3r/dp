import torch

from dreamer.action_scenario_executor import SequentialActionScenarioExecutor
from dreamer.traces import EpisodeTrace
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
        # empty trace → no players, phi is empty
        if not steps:
            return torch.zeros(0, dtype=self.computor._config.dtype)

        # ask computor for scenarios (Exact / Hierarchical / MC, possibly nested)
        scenarios = self.computor.create_scenarios(steps)
        # run each scenario on a fresh env copy with prefix caching
        scores = self.executor.execute(trace.query, scenarios)
        # compute per-step phi from the executor's scores
        phi = self.computor.compute_shapley(steps, scores)
        # release the cached scenario structure for the next trace
        self.computor.clear_cache()

        return phi
