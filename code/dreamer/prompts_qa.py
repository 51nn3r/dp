from dreamer.env import State


def _format_slots(cells: tuple[str, ...]) -> str:
    return "\n".join(f"[{idx}] {content}" for idx, content in enumerate(cells))


_GAME_FRAME = (
    "You are part of an agent solving language tasks step by step. Each tick has three phases:\n"
    "  1. Planning — output is the plan for the next step.\n"
    "  2. Action selection — either commit the final answer, or pick a cell to save the step's result into. "
    "Done by the actor (not you). The plan informs the choice.\n"
    "  3. Solving — produce the step's result, given the task, the plan, and the chosen action.\n"
)


class QAPlannerPromptBuilder:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def build(self, state: State) -> str:
        steps_left = self.max_steps - state.step_idx
        return (
            f"{_GAME_FRAME}\n"
            "You are in the planning phase. Describe the next step of the solution.\n"
            "\n"
            f"Task: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            "Next step:"
        )


class QAActorPromptBuilder:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def build(self, state: State, plan_text: str) -> str:
        n = len(state.cells)
        steps_left = self.max_steps - state.step_idx
        return (
            f"{_GAME_FRAME}\n"
            "You are in the action-selection phase. Pick the cell index to save this step's result into. "
            f"Reply with a single integer in [0, {n}).\n"
            "\n"
            f"Task: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Plan: {plan_text}\n"
            "Cell:"
        )


class QAResultPromptBuilder:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def build(self, state: State, plan_text: str, selected_cell_idx: int) -> str:
        steps_left = self.max_steps - state.step_idx
        return (
            f"{_GAME_FRAME}\n"
            "You are in the solving phase. Provide the result for this step. "
            f"It will be saved into cell {selected_cell_idx}.\n"
            "\n"
            f"Task: {state.query}\n"
            f"Steps left: {steps_left}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            f"Plan: {plan_text}\n"
            "Result:"
        )


class QACommitPromptBuilder:
    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def build(self, state: State) -> str:
        return (
            f"{_GAME_FRAME}\n"
            "You are in the solving phase. The result will be sent to output. "
            "Briefly answer the question.\n"
            "\n"
            f"Task: {state.query}\n"
            "Scratchpad:\n"
            f"{_format_slots(state.cells)}\n"
            "Answer:"
        )
