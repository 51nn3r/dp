import dataclasses

from dreamer.actor import CellSelector
from dreamer.cli_logger import CLILogger
from dreamer.env import Env, State
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.scoring import Scorer
from dreamer.traces import EpisodeTrace, StepTrace
from nn.providers.local.local_qa_model import LocalQAModel


def _extract_answer(state: State) -> str | None:
    for cell in reversed(state.cells):
        if cell.strip():
            return cell

    return None


def _is_solved(
    scorer: Scorer,
    query: str,
    steps: list[StepTrace],
    state: State,
) -> bool:
    interim = EpisodeTrace(
        query=query,
        steps=steps,
        final_state=state,
        final_answer=_extract_answer(state),
    )

    return scorer.score_trace(interim) == 1.0


class BatchedDreamerRolloutRunner:
    """Parallel rollouts: N queries, batched LLM calls per phase."""

    def __init__(
        self,
        env: Env,
        planner_qa_model: LocalQAModel,
        result_qa_model: LocalQAModel,
        cell_selector: CellSelector,
        planner_prompt_builder: PlannerPromptBuilder,
        result_prompt_builder: ResultPromptBuilder,
        scorer: Scorer,
        logger: CLILogger | None = None,
    ):
        self.env = env
        self.planner_qa_model = planner_qa_model
        self.result_qa_model = result_qa_model
        self.cell_selector = cell_selector
        self.planner_prompt_builder = planner_prompt_builder
        self.result_prompt_builder = result_prompt_builder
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
                # planner: batched generate for all active rollouts
                planner_prompts = [self.planner_prompt_builder.build(s) for s in cur_states]
                plan_texts = self.planner_qa_model.batch_answer(planner_prompts)
                # cell selector: batched if available
                decisions = self.cell_selector.batch_choose_cell(cur_states, plan_texts)
                # result: batched generate
                result_prompts = [
                    self.result_prompt_builder.build(s, p, d.cell_idx)
                    for s, p, d in zip(cur_states, plan_texts, decisions)
                ]
                result_texts = self.result_qa_model.batch_answer(result_prompts)
                # env step per active rollout (Env is single-state → restore/step)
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
                    # early stop: mark this rollout done if the answer is already correct
                    if _is_solved(self.scorer, queries[i], traces[i], states[i]):
                        states[i] = dataclasses.replace(states[i], done=True)

                tick += 1
                task.progress(tick, tick, msg=f'active={len(active)}')

        results: list[EpisodeTrace] = []
        for i, query in enumerate(queries):
            trace = EpisodeTrace(
                query=query,
                steps=traces[i],
                final_state=states[i],
                final_answer=_extract_answer(states[i]),
            )
            trace = dataclasses.replace(trace, final_score=self.scorer.score_trace(trace))
            results.append(trace)

        return results
