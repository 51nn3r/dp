import dataclasses

from dreamer.actor import CellSelector
from dreamer.env import Env, State
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.scoring import Scorer
from dreamer.traces import EpisodeTrace, StepTrace
from nn.interfaces.qa_model import QAModel


class DreamerRolloutRunner:
    def __init__(
        self,
        env: Env,
        planner_qa_model: QAModel,
        result_qa_model: QAModel,
        cell_selector: CellSelector,
        planner_prompt_builder: PlannerPromptBuilder,
        result_prompt_builder: ResultPromptBuilder,
        scorer: Scorer,
    ):
        self.env = env
        self.planner_qa_model = planner_qa_model
        self.result_qa_model = result_qa_model
        self.cell_selector = cell_selector
        self.planner_prompt_builder = planner_prompt_builder
        self.result_prompt_builder = result_prompt_builder
        self.scorer = scorer

    def run(self, query: str) -> EpisodeTrace:
        state = self.env.reset(query)
        steps: list[StepTrace] = []

        while not state.done:
            plan_text = self.planner_qa_model.answer(self.planner_prompt_builder.build(state))
            decision = self.cell_selector.choose_cell(state, plan_text)
            result_text = self.result_qa_model.answer(
                self.result_prompt_builder.build(state, plan_text, decision.cell_idx)
            )
            next_state = self.env.step(decision.cell_idx, result_text)

            steps.append(StepTrace(
                prev_state=state,
                plan_text=plan_text,
                selected_cell_idx=decision.cell_idx,
                actor_logits=decision.logits,
                actor_probs=decision.probs,
                result_text=result_text,
                next_state=next_state,
            ))
            state = next_state

            # early stop: scorer already returns 1.0 → no point spending more LLM calls
            if self._is_solved(query, steps, state):
                break

        trace = EpisodeTrace(
            query=query,
            steps=steps,
            final_state=state,
            final_answer=self._extract_answer(state),
        )

        return dataclasses.replace(trace, final_score=self.scorer.score_trace(trace))

    @staticmethod
    def _extract_answer(state: State) -> str | None:
        for cell in reversed(state.cells):
            if cell.strip():
                return cell

        return None

    def _is_solved(
        self,
        query: str,
        steps: list[StepTrace],
        state: State,
    ) -> bool:
        interim = EpisodeTrace(
            query=query,
            steps=steps,
            final_state=state,
            final_answer=self._extract_answer(state),
        )

        return self.scorer.score_trace(interim) == 1.0