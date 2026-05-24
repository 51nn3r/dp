from dreamer.env import State


def _format_slots(cells: tuple[str, ...]) -> str:
    return "\n".join(f"[{idx}] {content}" for idx, content in enumerate(cells))


class PlannerPromptBuilder:
    def __init__(self, max_steps: int = 4):
        self.max_steps = max_steps

    def build(self, state: State) -> str:
        steps_left = self.max_steps - state.step_idx
        return (
            "You solve arithmetic step by step using a scratchpad.\n"
            "Pick ONE subexpression to evaluate next, in one short sentence.\n"
            "If you can already compute the final answer this step, the hint should be that final value.\n"
            "\n"
            "Example.\n"
            "Problem: (2 + 3) * 4\n"
            "Steps left: 3\n"
            "Scratchpad:\n"
            "[0] \n"
            "[1] \n"
            "Next step: add 2 and 3\n"
            "\n"
            f"Problem: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            "Next step:"
        )


class ActorPromptBuilder:
    def __init__(self, max_steps: int = 4):
        self.max_steps = max_steps

    def build(self, state: State, plan_text: str) -> str:
        n = len(state.cells)
        steps_left = self.max_steps - state.step_idx
        return (
            f"You solve arithmetic with a scratchpad of {n} slots.\n"
            "Pick the slot to write the next intermediate value into. "
            f"Reply with a single integer in [0, {n}).\n"
            "\n"
            f"Problem: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Next step: {plan_text}\n"
            "Slot:"
        )


class ResultPromptBuilder:
    def __init__(self, max_steps: int = 4):
        self.max_steps = max_steps

    def build(self, state: State, plan_text: str, selected_cell_idx: int) -> str:
        steps_left = self.max_steps - state.step_idx
        return (
            "You solve arithmetic step by step using a scratchpad.\n"
            "Compute the requested subexpression and reply with just the number.\n"
            "\n"
            "Example.\n"
            "Problem: (2 + 3) * 4\n"
            "Steps left: 3\n"
            "Next step: add 2 and 3\n"
            "Value: 5\n"
            "\n"
            f"Problem: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Next step: {plan_text}\n"
            f"Writing into slot [{selected_cell_idx}].\n"
            "Value:"
        )


class CommitPromptBuilder:
    def build(self, state: State) -> str:
        return (
            "You solve arithmetic step by step. The scratchpad below holds your intermediate work.\n"
            "Reply with just the final numeric answer to the problem.\n"
            "\n"
            f"Problem: {state.query}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            "Final answer:"
        )