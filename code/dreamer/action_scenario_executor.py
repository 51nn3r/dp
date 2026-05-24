from dreamer.actor import CellSelector
from dreamer.cli_logger import CLILogger
from dreamer.env import Env, State
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.scoring import Scorer
from dreamer.traces import EpisodeTrace, StepTrace
from nn.interfaces.qa_model import QAModel
from shapley.types import ActionScenario


# cache key: tuple of `is_all_enabled` bools per scenario step up to current position
_PrefixKey = tuple[bool, ...]
_PrefixEntry = tuple[State, list[StepTrace]]


class SequentialActionScenarioExecutor:
    def __init__(
        self,
        env: Env,
        planner_qa_model: QAModel,
        result_qa_model: QAModel,
        commit_qa_model: QAModel,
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
        # partial masks would need per-component fallback (Phase 8); reject early
        for scenario in scenarios:
            self._validate_masks(scenario)

        # empty prefix corresponds to env.reset(query) with zero steps executed
        initial_state = self.env.reset(query)
        cache: dict[_PrefixKey, _PrefixEntry] = {(): (initial_state, [])}
        scores: dict[str, float] = {}
        n_total = len(scenarios)

        with self.logger.task(f'shapley scenarios (query={query!r}, n={n_total})') as task:
            llm_at_start = self._llm_call_count()
            for sc_idx, scenario in enumerate(scenarios):
                # reuse the longest matching prefix to avoid duplicate LLM calls
                state, partial = self._restore_longest_prefix(cache, scenario)
                self.env.restore(state)
                executed_so_far = self._executed_prefix_length(partial, scenario)
                for step_idx in range(executed_so_far, len(scenario.steps)):
                    step_scn = scenario.steps[step_idx]
                    prefix_key = self._prefix_key(scenario, step_idx + 1)
                    # skipped step — state untouched, just record the prefix
                    if step_scn.mask.is_all_disabled:
                        cache[prefix_key] = (state, list(partial))
                        continue

                    # env already terminated — further steps cannot run
                    if state.done:
                        cache[prefix_key] = (state, list(partial))
                        continue

                    step_trace, next_state = self._execute_step(state)
                    partial.append(step_trace)
                    state = next_state
                    cache[prefix_key] = (state, list(partial))

                scores[scenario.scenario_id] = self._score(query, state, partial)
                mask_str = ''.join(
                    '1' if s.mask.is_all_enabled else '0' for s in scenario.steps
                )
                llm_calls = self._llm_call_count() - llm_at_start
                task.progress(
                    sc_idx + 1, n_total,
                    msg=f'mask={mask_str} V={scores[scenario.scenario_id]:+.3f} llm_calls={llm_calls}',
                )

        return scores

    def _llm_call_count(self) -> int:
        # best-effort counter if the QAModel exposes one; otherwise 0
        planner = getattr(self.planner_qa_model, 'call_count', None)
        result = getattr(self.result_qa_model, 'call_count', None)
        return int(planner or 0) + int(result or 0)

    def _execute_step(self, state: State) -> tuple[StepTrace, State]:
        # plan → cell → result, exactly the order from a real rollout
        plan_text = self.planner_qa_model.answer(self.planner_prompt_builder.build(state))
        decision = self.cell_selector.choose_cell(state, plan_text)
        result_text = self.result_qa_model.answer(
            self.result_prompt_builder.build(state, plan_text, decision.cell_idx),
        )
        next_state = self.env.step(decision.cell_idx, result_text)
        step_trace = StepTrace(
            prev_state=state,
            plan_text=plan_text,
            selected_cell_idx=decision.cell_idx,
            actor_logits=decision.logits,
            actor_probs=decision.probs,
            result_text=result_text,
            next_state=next_state,
        )

        return step_trace, next_state

    @staticmethod
    def _validate_masks(scenario: ActionScenario) -> None:
        for step_scn in scenario.steps:
            if not (step_scn.mask.is_all_enabled or step_scn.mask.is_all_disabled):
                raise NotImplementedError(
                    "partial ActionComponentMask is a Phase 8 extension (SPEC.md); "
                    f"got step_idx={step_scn.step_idx}: {step_scn.mask}"
                )

    @staticmethod
    def _prefix_key(scenario: ActionScenario, length: int) -> _PrefixKey:
        return tuple(s.mask.is_all_enabled for s in scenario.steps[:length])

    @classmethod
    def _restore_longest_prefix(
        cls,
        cache: dict[_PrefixKey, _PrefixEntry],
        scenario: ActionScenario,
    ) -> tuple[State, list[StepTrace]]:
        # try longest-match first; empty prefix always exists
        for length in range(len(scenario.steps), -1, -1):
            key = cls._prefix_key(scenario, length)
            entry = cache.get(key)
            if entry is not None:
                state, partial = entry
                return state, list(partial)

        raise RuntimeError("cache must contain the empty prefix")

    @staticmethod
    def _executed_prefix_length(
        partial: list[StepTrace],
        scenario: ActionScenario,
    ) -> int:
        # find how many of scenario.steps the restored partial already covers
        executed = 0
        consumed = 0
        for step_scn in scenario.steps:
            if executed >= len(partial):
                break

            if step_scn.mask.is_all_enabled:
                executed += 1

            consumed += 1

        return consumed

    def _score(
        self,
        query: str,
        final_state: State,
        partial: list[StepTrace],
    ) -> float:
        # always run commit on top of whatever scratchpad the scenario left behind
        self.env.restore(final_state)
        commit_text = self.commit_qa_model.answer(self.commit_prompt_builder.build(final_state))
        committed = self.env.commit(commit_text)
        trace = EpisodeTrace(
            query=query,
            steps=partial,
            final_state=committed,
            final_answer=commit_text,
        )

        return self.scorer.score_trace(trace)
