from dataclasses import dataclass, field
from enum import StrEnum


class TrainingPart(StrEnum):
    FULL_MODEL = "full_model"
    ATTENTION = "attention"
    MLP = "mlp"
    HEAD = "head"
    EMBEDDINGS = "embeddings"
    LORA_ADAPTERS = "lora_adapters"
    XGB_COMPONENT = "xgb_component"
    CUSTOM = "custom"


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model_id: str | None = None
    metrics: dict = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    logs_path: str | None = None
    metadata: dict = field(default_factory=dict)