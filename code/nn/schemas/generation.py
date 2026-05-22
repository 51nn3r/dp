from dataclasses import dataclass, field

import torch


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationRequest:
    prompt: str
    max_new_tokens: int = 64
    top_k: int | None = None
    temperature: float = 1.0
    return_logits: bool = False
    return_topk: bool = False
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationResult:
    text: str
    token_ids: list[int] | torch.Tensor | None = None

    logits: torch.Tensor | None = None
    topk_ids: torch.Tensor | None = None
    topk_probs: torch.Tensor | None = None
    topk_logits: torch.Tensor | None = None

    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class DifferentiableGenerationResult:
    target_token_ids: torch.Tensor
    logits: torch.Tensor
    topk_ids: torch.Tensor
    topk_logits: torch.Tensor
    topk_probs: torch.Tensor
    soft_embeddings: torch.Tensor
    ce_loss: torch.Tensor | None = None
    metadata: dict = field(default_factory=dict)