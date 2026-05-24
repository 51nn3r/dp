"""Manual demo of RealCounterfactualShapleyTargetBuilder.

Runs a real (fake) rollout, then asks the builder for per-step phi values.
Demonstrates that the builder composes computor + executor and yields a
dense reward signal whose sum matches V(N) - V(empty).

Usage:
    python scripts/demo_real_shapley_targets.py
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
from dreamer.real_shapley_targets import (  # noqa: E402
    RealCounterfactualShapleyTargetBuilder,
)
from dreamer.rollout import DreamerRolloutRunner
from dreamer.scoring import ArithmeticScorer
from shapley import (
    ExactShapleyComputor,
    HierarchicalConfig,
    HierarchicalShapleyComputor,
)


class FakePlannerModel:
    def answer(self, prompt: str) -> str:
        return "compute the operation"


class FakeResultModel:
    """Returns the exact arithmetic answer parsed from the prompt's query line."""

    def answer(self, prompt: str) -> str:
        for line in prompt.splitlines():
            if line.startswith("Query: "):
                expr = line[len("Query: "):].strip()
                try:
                    return str(int(eval(expr, {"__builtins__": {}}, {})))
                except Exception:
                    return "0"

        return "0"


class FirstEmptyCellSelector(CellSelector):
    def choose_cell(self, state: State, plan_text: str | None = None) -> ActorDecision:
        for idx, cell in enumerate(state.cells):
            if cell == "":
                return ActorDecision(cell_idx=idx)

        return ActorDecision(cell_idx=state.step_idx % len(state.cells))


def print_section(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def build_pipeline(max_steps: int):
    env = Env(n_cells=2, max_steps=max_steps)
    planner = FakePlannerModel()
    result = FakeResultModel()
    selector = FirstEmptyCellSelector()
    scorer = ArithmeticScorer()
    planner_pb = PlannerPromptBuilder()
    result_pb = ResultPromptBuilder()
    commit_pb = CommitPromptBuilder()
    rollout = DreamerRolloutRunner(
        env=env,
        planner_qa_model=planner,
        result_qa_model=result,
        commit_qa_model=result,
        cell_selector=selector,
        planner_prompt_builder=planner_pb,
        result_prompt_builder=result_pb,
        commit_prompt_builder=commit_pb,
        scorer=scorer,
    )
    executor = SequentialActionScenarioExecutor(
        env=env,
        planner_qa_model=planner,
        result_qa_model=result,
        commit_qa_model=result,
        cell_selector=selector,
        planner_prompt_builder=planner_pb,
        result_prompt_builder=result_pb,
        commit_prompt_builder=commit_pb,
        scorer=scorer,
    )

    return rollout, executor


def run_demo(label: str, query: str, max_steps: int, computor) -> None:
    print_section(label)
    print(f"query           = {query!r}")
    print(f"max_steps       = {max_steps}")
    print(f"computor        = {type(computor).__name__}")

    rollout, executor = build_pipeline(max_steps)
    # real rollout produces the trace whose steps will be the Shapley players
    trace = rollout.run(query)
    print(f"trace.steps     = {len(trace.steps)}")
    print(f"trace.final     = answer={trace.final_answer!r} score={trace.final_score}")

    builder = RealCounterfactualShapleyTargetBuilder(computor=computor, executor=executor)
    phi = builder.build(trace)
    print(f"\nphi             = {[f'{v:+.4f}' for v in phi.tolist()]}")
    print(f"sum(phi)        = {phi.sum().item():+.6f}")
    print(f"(expected ≈ trace.final_score = {trace.final_score})")


def main() -> None:
    # 1. Short trace with Exact computor — all 2^T scenarios run
    run_demo(
        "Exact computor — '3 + 5', max_steps=2",
        query="3 + 5",
        max_steps=2,
        computor=ExactShapleyComputor(),
    )

    # 2. Same trace via Hierarchical(Exact) — fewer scenarios, same phi
    run_demo(
        "Hierarchical(Exact) — '3 + 5', max_steps=2",
        query="3 + 5",
        max_steps=2,
        computor=HierarchicalShapleyComputor(
            HierarchicalConfig(groups_per_level=2, wrappee=ExactShapleyComputor()),
        ),
    )

    # 3. Longer trace (T=3) with Exact — 8 scenarios
    run_demo(
        "Exact computor — '7 + 11', max_steps=3",
        query="7 + 11",
        max_steps=3,
        computor=ExactShapleyComputor(),
    )


if __name__ == "__main__":
    main()
