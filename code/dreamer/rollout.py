import dataclasses

from dreamer.actor import CellSelector
from dreamer.env import Env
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
        commit_qa_model: QAModel,
        cell_selector: CellSelector,
        planner_prompt_builder: PlannerPromptBuilder,
        result_prompt_builder: ResultPromptBuilder,
        commit_prompt_builder,
        scorer: Scorer,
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

        # commit: always one extra LLM call after thinking, even if scratchpad is empty
        commit_text = self.commit_qa_model.answer(self.commit_prompt_builder.build(state))
        final_state = self.env.commit(commit_text)
        trace = EpisodeTrace(
            query=query,
            steps=steps,
            final_state=final_state,
            final_answer=commit_text,
        )

        return dataclasses.replace(trace, final_score=self.scorer.score_trace(trace))