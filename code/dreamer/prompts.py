from dreamer.env import State


def _format_cells(cells: tuple[str, ...]) -> str:
    return "\n".join(f"[{idx}] {content}" for idx, content in enumerate(cells))


class PlannerPromptBuilder:
    def build(self, state: State) -> str:
        return (
            f"Query: {state.query}\n"
            f"\n"
            f"Cells:\n"
            f"{_format_cells(state.cells)}\n"
            f"\n"
            f"Describe the next reasoning step in one short sentence:"
        )


class ActorPromptBuilder:
    def build(self, state: State, plan_text: str) -> str:
        return (
            f"Query: {state.query}\n"
            f"\n"
            f"Cells:\n"
            f"{_format_cells(state.cells)}\n"
            f"\n"
            f"Next step: {plan_text}\n"
            f"\n"
            f"Which cell index should we write to? "
            f"Reply with a single integer in [0, {len(state.cells)})."
        )


class ResultPromptBuilder:
    def build(self, state: State, plan_text: str, selected_cell_idx: int) -> str:
        return (
            f"Query: {state.query}\n"
            f"\n"
            f"Cells:\n"
            f"{_format_cells(state.cells)}\n"
            f"\n"
            f"Next step: {plan_text}\n"
            f"\n"
            f"Compute the value to write into cell [{selected_cell_idx}]. "
            f"Reply with just the value:"
        )