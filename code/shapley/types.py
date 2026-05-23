from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ActionComponent(StrEnum):
    GENERATE_PLAN = "generate_plan"
    SELECT_CELL = "select_cell"
    GENERATE_RESULT = "generate_result"


@dataclass(frozen=True, slots=True, kw_only=True)
class ActionComponentMask:
    generate_plan: bool
    select_cell: bool
    generate_result: bool

    @classmethod
    def all_enabled(cls) -> "ActionComponentMask":
        return cls(generate_plan=True, select_cell=True, generate_result=True)

    @classmethod
    def all_disabled(cls) -> "ActionComponentMask":
        return cls(generate_plan=False, select_cell=False, generate_result=False)

    @property
    def is_all_enabled(self) -> bool:
        return self.generate_plan and self.select_cell and self.generate_result

    @property
    def is_all_disabled(self) -> bool:
        return not (self.generate_plan or self.select_cell or self.generate_result)


@dataclass(frozen=True, slots=True, kw_only=True)
class StepActionScenario:
    step_idx: int
    mask: ActionComponentMask


@dataclass(frozen=True, slots=True, kw_only=True)
class ActionScenario:
    scenario_id: str
    query: str
    steps: tuple[StepActionScenario, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class ActionScenarioResult:
    scenario_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
