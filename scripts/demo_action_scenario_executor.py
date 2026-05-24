"""Manual demo of SequentialActionScenarioExecutor with prefix caching.

Uses fake QAModels (deterministic text generators) so we can count how many
LLM calls each scenario actually triggers and verify that prefix caching
re-uses identical prefixes across scenarios.

Usage:
    python scripts/demo_action_scenario_executor.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from dreamer.action_scenario_executor import (  # noqa: E402
    SequentialActionScenarioExecutor,
)
from dreamer.actor import ActorDecision, CellSelector
from dreamer.env import Env, State
from dreamer.prompts import CommitPromptBuilder, PlannerPromptBuilder, ResultPromptBuilder
from dreamer.scoring import ArithmeticScorer
from shapley import ExactShapleyComputor
from shapley.types import ActionScenario


class CountingPlannerModel:
    """Fake planner LLM: returns a constant plan; counts how often it is called."""

    def __init__(self):
        self.calls = 0

    def answer(self, prompt: str) -> str:
        self.calls += 1
        return "add the two operands"


class CountingResultModel:
    """Fake result LLM: returns the correct sum of the query (assumes 'A + B' form)."""

    def __init__(self):
        self.calls = 0

    def answer(self, prompt: str) -> str:
        self.calls += 1
        # parse query line `Query: A + B` and return A+B as string
        for line in prompt.splitlines():
            if line.startswith("Query: "):
                expr = line[len("Query: "):].strip()
                try:
                    return str(int(eval(expr, {"__builtins__": {}}, {})))
                except Exception:
                    return "0"

        return "0"


class FirstEmptyCellSelector(CellSelector):
    """Trivial selector — writes to the first empty cell, then cycles."""

    def choose_cell(self, state: State, plan_text: str | None = None) -> ActorDecision:
        for idx, cell in enumerate(state.cells):
            if cell == "":
                return ActorDecision(cell_idx=idx)

        return ActorDecision(cell_idx=state.step_idx % len(state.cells))


def print_section(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def build_executor():
    env = Env(n_cells=2, max_steps=3)
    planner = CountingPlannerModel()
    result = CountingResultModel()
    selector = FirstEmptyCellSelector()
    executor = SequentialActionScenarioExecutor(
        env=env,
        planner_qa_model=planner,
        result_qa_model=result,
        commit_qa_model=result,
        cell_selector=selector,
        planner_prompt_builder=PlannerPromptBuilder(),
        result_prompt_builder=ResultPromptBuilder(),
        commit_prompt_builder=CommitPromptBuilder(),
        scorer=ArithmeticScorer(),
    )

    return executor, planner, result


def run_demo(label: str, query: str, scenarios: list[ActionScenario]) -> None:
    print_section(label)
    print(f"query           = {query!r}")
    print(f"scenarios       = {len(scenarios)}")

    executor, planner, result = build_executor()
    scores = executor.execute(query, scenarios)

    # show scenarios sorted by id for stable output
    print("\nscores by scenario:")
    for sc in scenarios:
        enabled = tuple(s.step_idx for s in sc.steps if s.mask.is_all_enabled)
        mask_str = "".join("1" if s.mask.is_all_enabled else "0" for s in sc.steps)
        print(f"  mask={mask_str}  enabled={enabled!s:<18}  V={scores[sc.scenario_id]:+.4f}")

    print(f"\nplanner calls   = {planner.calls}")
    print(f"result calls    = {result.calls}")
    naive_planner_calls = sum(
        sum(1 for s in sc.steps if s.mask.is_all_enabled) for sc in scenarios
    )
    print(f"naive (no cache)= {naive_planner_calls} planner calls")
    saved = naive_planner_calls - planner.calls
    print(f"saved by cache  = {saved}")


def main() -> None:
    # Exact Shapley on a 2-step env — 4 scenarios: {}, {0}, {1}, {0,1}
    computor = ExactShapleyComputor()
    scenarios = computor.create_scenarios([0, 1])
    run_demo(
        "Exact computor, T=2 — '3 + 5'",
        query="3 + 5",
        scenarios=scenarios,
    )

    # Same Exact pattern on T=3 — 8 scenarios; expect heavier prefix reuse
    computor2 = ExactShapleyComputor()
    scenarios3 = computor2.create_scenarios([0, 1, 2])
    run_demo(
        "Exact computor, T=3 — '7 + 11'",
        query="7 + 11",
        scenarios=scenarios3,
    )


if __name__ == "__main__":
    main()