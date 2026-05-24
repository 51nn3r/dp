"""Free-scratchpad QA prompt builders.

Mirror of `prompts.py` (Planner / Actor / Result) but worded for open-ended
QA: each slot may hold a sub-question, a fact, a partial conclusion, or the
final answer — the LLM decides. We tell the model that the *highest-numbered*
slot is the canonical final-answer slot, because `DreamerRolloutRunner._extract_answer`
takes the highest non-empty slot when scoring.
"""

from dreamer.env import State


def _format_slots(cells: tuple[str, ...]) -> str:
    return "\n".join(f"[{idx}] {content}" for idx, content in enumerate(cells))


class QAPlannerPromptBuilder:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def build(self, state: State) -> str:
        steps_left = self.max_steps - state.step_idx
        n = len(state.cells)
        return (
            "You are solving a tricky question by thinking step by step "
            f"into a scratchpad of {n} slots.\n"
            "Each slot may hold any intermediate thought: a sub-question, a fact, "
            "a partial conclusion, or the final answer when you are ready.\n"
            "Describe what to write next in one short sentence.\n"
            f"When you commit to the final answer, that note must go into slot [{n - 1}].\n"
            "\n"
            f"Question: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            "Next note:"
        )


class QAActorPromptBuilder:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def build(self, state: State, plan_text: str) -> str:
        n = len(state.cells)
        steps_left = self.max_steps - state.step_idx
        return (
            f"You are solving a tricky question with a scratchpad of {n} slots.\n"
            f"Pick the slot to write the next note into. By convention slot [{n - 1}] "
            "is reserved for the final answer — use it when (and only when) the next note is the final commit.\n"
            f"Reply with a single integer in [0, {n}).\n"
            "\n"
            f"Question: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Next note: {plan_text}\n"
            "Slot:"
        )


class QAResultPromptBuilder:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def build(self, state: State, plan_text: str, selected_cell_idx: int) -> str:
        steps_left = self.max_steps - state.step_idx
        n = len(state.cells)
        is_answer_slot = selected_cell_idx == n - 1
        slot_role = (
            "This is the final-answer slot — write the full answer to the original question here."
            if is_answer_slot else
            "Write the intermediate note described below. Keep it short."
        )
        return (
            "You are solving a tricky question by thinking step by step into a scratchpad.\n"
            f"{slot_role}\n"
            "\n"
            f"Question: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Next note: {plan_text}\n"
            f"Writing into slot [{selected_cell_idx}].\n"
            "Content:"
        )