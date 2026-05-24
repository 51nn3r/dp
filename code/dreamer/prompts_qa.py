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
            "or a partial conclusion.\n"
            "Describe what to write next in one short sentence.\n"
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
            f"Pick the slot to write the next note into. Reply with a single integer in [0, {n}).\n"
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
        return (
            "You are solving a tricky question by thinking step by step into a scratchpad.\n"
            "Write the intermediate note described below. Keep it short — one phrase or sentence.\n"
            "\n"
            f"Question: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Next note: {plan_text}\n"
            f"Writing into slot [{selected_cell_idx}].\n"
            "Content:"
        )


class QACommitPromptBuilder:
    def build(self, state: State) -> str:
        return (
            "You are answering a tricky question. The scratchpad below holds your intermediate notes.\n"
            "Reply with the final answer in a single concise sentence (about 10 to 20 words).\n"
            "No preamble, no meta-commentary, just the answer.\n"
            "\n"
            f"Question: {state.query}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            "Final answer:"
        )