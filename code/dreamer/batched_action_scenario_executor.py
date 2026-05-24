from dreamer.actor import CellSelector
from dreamer.cli_logger import CLILogger
from dreamer.env import Env, State
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.scoring import Scorer
from dreamer.traces import EpisodeTrace, StepTrace
from nn.providers.local.local_qa_model import LocalQAModel
from shapley.types import ActionScenario


class BatchedActionScenarioExecutor:
    """Runs all scenarios in lockstep, batching planner/selector/result calls.

    Each step_idx (0..max_steps) collects every scenario whose corresponding
    step is `all_enabled` and whose env is not yet done. Their prompts are
    padded + masked and passed to one model.generate call per phase (planner,
    cell selector, result). Skipped steps (all_disabled) and finished envs
    simply keep their current state.

    Trade-off vs SequentialActionScenarioExecutor: no prefix cache, but a
    single batched generate is ~B× faster than B sequential ones on GPU.
    """

    def __init__(
        self,
        env: Env,
        planner_qa_model: LocalQAModel,
        result_qa_model: LocalQAModel,
        commit_qa_model: LocalQAModel,
        cell_selector: CellSelector,
        planner_prompt_builder: PlannerPromptBuilder,
        result_prompt_builder: ResultPromptBuilder,
        commit_prompt_builder,
        scorer: Scorer,
        logger: CLILogger | None = None,
    ):
        self.env = env
        self.planner_qa_model = planner_qa_model
        self.result_qa_model = result_qa_model
        self.commit_qa_model = commit_qa_model
        self.cell_selector = cell_selector
        self.planner_prompt_builder = planner_prompt_builder
        self.result_prompt_builder = result_prompt_builder
        self.commit_prompt_builder = commit_prompt_builder
        self.scorer = scorer
        self.logger = logger or CLILogger(enabled=False)

    def execute(
        self,
        query: str,
        scenarios: list[ActionScenario],
    ) -> dict[str, float]:
        for scenario in scenarios:
            self._validate_masks(scenario)

        n = len(scenarios)
        if n == 0:
            return {}

        # one env state + accumulated partial trace per scenario
        initial = self.env.reset(query)
        states: list[State] = [initial] * n
        traces: list[list[StepTrace]] = [[] for _ in range(n)]
        max_steps = max(len(s.steps) for s in scenarios)

        with self.logger.task(f'batched scenarios (query={query!r}, n={n}, max_steps={max_steps})') as task:
            for step_idx in range(max_steps):
                active: list[int] = []
                for i, scenario in enumerate(scenarios):
                    if step_idx >= len(scenario.steps):
                        continue

                    if states[i].done:
                        continue

                    if scenario.steps[step_idx].mask.is_all_disabled:
                        continue

                    active.append(i)

                if not active:
                    task.progress(step_idx + 1, max_steps, msg='active=0 (all skipped/done)')
                    continue

                cur_states = [states[i] for i in active]
                # planner: one batched generate for all active scenarios
                planner_prompts = [self.planner_prompt_builder.build(s) for s in cur_states]
                plan_texts = self.planner_qa_model.batch_answer(planner_prompts)
                # cell selector: batched if the selector supports it
                decisions = self.cell_selector.batch_choose_cell(cur_states, plan_texts)
                # result: another batched generate
                result_prompts = [
                    self.result_prompt_builder.build(s, p, d.cell_idx)
                    for s, p, d in zip(cur_states, plan_texts, decisions)
                ]
                result_texts = self.result_qa_model.batch_answer(result_prompts)
                # apply env.step per scenario; env is single-state so restore/step
                for k, i in enumerate(active):
                    self.env.restore(states[i])
                    next_state = self.env.step(decisions[k].cell_idx, result_texts[k])
                    step_trace = StepTrace(
                        prev_state=cur_states[k],
                        plan_text=plan_texts[k],
                        selected_cell_idx=decisions[k].cell_idx,
                        actor_logits=decisions[k].logits,
                        actor_probs=decisions[k].probs,
                        result_text=result_texts[k],
                        next_state=next_state,
                    )
                    traces[i].append(step_trace)
                    states[i] = next_state

                task.progress(
                    step_idx + 1, max_steps,
                    msg=f'active={len(active)} batch_calls=3',
                )

        # batched commit phase — one LLM call per scenario, all batched together
        commit_prompts = [self.commit_prompt_builder.build(s) for s in states]
        commit_texts = self.commit_qa_model.batch_answer(commit_prompts)
        scores: dict[str, float] = {}
        for i, scenario in enumerate(scenarios):
            self.env.restore(states[i])
            committed = self.env.commit(commit_texts[i])
            trace = EpisodeTrace(
                query=query,
                steps=traces[i],
                final_state=committed,
                final_answer=commit_texts[i],
            )
            scores[scenario.scenario_id] = self.scorer.score_trace(trace)

        return scores

    @staticmethod
    def _validate_masks(scenario: ActionScenario) -> None:
        for step_scn in scenario.steps:
            if not (step_scn.mask.is_all_enabled or step_scn.mask.is_all_disabled):
                raise NotImplementedError(
                    "partial ActionComponentMask is a Phase 8 extension (SPEC.md); "
                    f"got step_idx={step_scn.step_idx}: {step_scn.mask}"
                )
