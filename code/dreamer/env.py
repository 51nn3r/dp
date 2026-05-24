import dataclasses
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class State:
    query: str
    cells: tuple[str, ...]
    step_idx: int
    done: bool
    final_answer: str | None = None

    def replace(self, **changes) -> "State":
        return dataclasses.replace(self, **changes)


class Env:
    def __init__(self, n_cells: int, max_steps: int):
        if n_cells < 1:
            raise ValueError(f"n_cells must be >= 1, got {n_cells}")

        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")

        self.n_cells = n_cells
        # max_steps counts thinking steps only; commit always runs after
        self.max_steps = max_steps
        self._state: State | None = None

    @property
    def state(self) -> State:
        if self._state is None:
            raise RuntimeError("env not initialized: call reset() first")

        return self._state

    def reset(self, query: str) -> State:
        self._state = State(
            query=query,
            cells=("",) * self.n_cells,
            step_idx=0,
            done=False,
            final_answer=None,
        )

        return self._state

    def step(self, cell_idx: int, content: str) -> State:
        if self._state is None:
            raise RuntimeError("env not initialized: call reset() first")

        if self._state.done:
            raise RuntimeError("episode terminated; call reset() to start a new one")

        if not 0 <= cell_idx < self.n_cells:
            raise ValueError(f"cell_idx {cell_idx} out of range [0, {self.n_cells})")

        new_cells = self._state.cells[:cell_idx] + (content,) + self._state.cells[cell_idx + 1:]
        new_step_idx = self._state.step_idx + 1
        # done flips to True after the last thinking step — commit must follow
        self._state = self._state.replace(
            cells=new_cells,
            step_idx=new_step_idx,
            done=new_step_idx >= self.max_steps,
        )

        return self._state

    def commit(self, answer: str) -> State:
        if self._state is None:
            raise RuntimeError("env not initialized: call reset() first")

        # commit records the final answer; idempotent if state already done
        self._state = self._state.replace(final_answer=answer, done=True)

        return self._state

    def snapshot(self) -> State:
        if self._state is None:
            raise RuntimeError("env not initialized: call reset() first")

        return self._state

    def restore(self, snapshot: State) -> State:
        self._state = snapshot

        return snapshot