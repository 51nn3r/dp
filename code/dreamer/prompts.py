from dreamer.env import State


def _format_slots(cells: tuple[str, ...]) -> str:
    return "\n".join(f"[{idx}] {content}" for idx, content in enumerate(cells))


class PlannerPromptBuilder:
    def build(self, state: State) -> str:
        return (
            "You solve arithmetic step by step using a scratchpad.\n"
            "Pick ONE subexpression to evaluate next, in one short sentence.\n"
            "\n"
            "Example.\n"
            "Problem: (2 + 3) * 4\n"
            "Scratchpad:\n"
            "[0] \n"
            "[1] \n"
            "Next step: add 2 and 3\n"
            "\n"
            f"Problem: {state.query}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            "Next step:"
        )


class ActorPromptBuilder:
    def build(self, state: State, plan_text: str) -> str:
        n = len(state.cells)
        return (
            f"You solve arithmetic with a scratchpad of {n} slots.\n"
            "Pick the slot to write the next intermediate value into. "
            f"Reply with a single integer in [0, {n}).\n"
            "\n"
            f"Problem: {state.query}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Next step: {plan_text}\n"
            "Slot:"
        )


class ResultPromptBuilder:
    def build(self, state: State, plan_text: str, selected_cell_idx: int) -> str:
        return (
            "You solve arithmetic step by step using a scratchpad.\n"
            "Compute the requested subexpression and reply with just the number.\n"
            "\n"
            "Example.\n"
            "Problem: (2 + 3) * 4\n"
            "Next step: add 2 and 3\n"
            "Value: 5\n"
            "\n"
            f"Problem: {state.query}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Next step: {plan_text}\n"
            f"Writing into slot [{selected_cell_idx}].\n"
            "Value:"
        )