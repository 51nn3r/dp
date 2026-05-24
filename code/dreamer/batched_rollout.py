import dataclasses

from dreamer.actor import CellSelector
from dreamer.cli_logger import CLILogger
from dreamer.env import Env, State
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.scoring import Scorer
from dreamer.traces import EpisodeTrace, StepTrace
from nn.providers.local.local_qa_model import LocalQAModel


class BatchedDreamerRolloutRunner:
    """Parallel rollouts: N queries, batched LLM calls per phase + one batched commit at the end."""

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

    def run(self, query: str) -> EpisodeTrace:
        return self.run_batch([query])[0]

    def run_batch(self, queries: list[str]) -> list[EpisodeTrace]:
        if not queries:
            return []

        n = len(queries)
        states: list[State] = [self.env.reset(q) for q in queries]
        traces: list[list[StepTrace]] = [[] for _ in range(n)]

        with self.logger.task(f'batched rollouts (n={n})') as task:
            tick = 0
            while True:
                active = [i for i, s in enumerate(states) if not s.done]
                if not active:
                    break

                cur_states = [states[i] for i in active]
                planner_prompts = [self.planner_prompt_builder.build(s) for s in cur_states]
                plan_texts = self.planner_qa_model.batch_answer(planner_prompts)
                decisions = self.cell_selector.batch_choose_cell(cur_states, plan_texts)
                result_prompts = [
                    self.result_prompt_builder.build(s, p, d.cell_idx)
                    for s, p, d in zip(cur_states, plan_texts, decisions)
                ]
                result_texts = self.result_qa_model.batch_answer(result_prompts)
                for k, i in enumerate(active):
                    self.env.restore(states[i])
                    next_state = self.env.step(decisions[k].cell_idx, result_texts[k])
                    traces[i].append(StepTrace(
                        prev_state=cur_states[k],
                        plan_text=plan_texts[k],
                        selected_cell_idx=decisions[k].cell_idx,
                        actor_logits=decisions[k].logits,
                        actor_probs=decisions[k].probs,
                        result_text=result_texts[k],
                        next_state=next_state,
                    ))
                    states[i] = next_state

                tick += 1
                task.progress(tick, tick, msg=f'active={len(active)}')

            # batched commit phase — one LLM call per rollout, all batched together
            commit_prompts = [self.commit_prompt_builder.build(s) for s in states]
            commit_texts = self.commit_qa_model.batch_answer(commit_prompts)
            for i in range(n):
                self.env.restore(states[i])
                states[i] = self.env.commit(commit_texts[i])

        results: list[EpisodeTrace] = []
        for i, query in enumerate(queries):
            trace = EpisodeTrace(
                query=query,
                steps=traces[i],
                final_state=states[i],
                final_answer=commit_texts[i],
            )
            trace = dataclasses.replace(trace, final_score=self.scorer.score_trace(trace))
            results.append(trace)

        return results