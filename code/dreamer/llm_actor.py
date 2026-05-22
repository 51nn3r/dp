from dataclasses import dataclass, field

import torch
from torch import nn

from dreamer.llm_latent import SoftTokenLatentProjector
from nn.providers.local.local_qa_model import LocalQAModel


@dataclass(frozen=True, slots=True, kw_only=True)
class LLMTopKLatentOutput:
    latent: torch.Tensor
    ce_loss: torch.Tensor
    topk_ids: torch.Tensor
    topk_probs: torch.Tensor
    metadata: dict = field(default_factory=dict)


class LLMTopKPlanGenerator(nn.Module):
    def __init__(
        self,
        qa_model: LocalQAModel,
        projector: SoftTokenLatentProjector,
        top_k: int = 20,
    ):
        super().__init__()
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        self.qa_model = qa_model
        self.projector = projector
        self.top_k = top_k

    def forward(self, prompt: str, target_text: str) -> LLMTopKLatentOutput:
        return _generate_latent(self.qa_model, self.projector, prompt, target_text, self.top_k)


class LLMTopKResultGenerator(nn.Module):
    def __init__(
        self,
        qa_model: LocalQAModel,
        projector: SoftTokenLatentProjector,
        top_k: int = 20,
    ):
        super().__init__()
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        self.qa_model = qa_model
        self.projector = projector
        self.top_k = top_k

    def forward(self, prompt: str, target_text: str) -> LLMTopKLatentOutput:
        return _generate_latent(self.qa_model, self.projector, prompt, target_text, self.top_k)


def _generate_latent(
    qa_model: LocalQAModel,
    projector: SoftTokenLatentProjector,
    prompt: str,
    target_text: str,
    top_k: int,
) -> LLMTopKLatentOutput:
    result = qa_model.forward_topk_embeddings(
        prompt=prompt,
        target_text=target_text,
        top_k=top_k,
    )
    latent = projector(result.soft_embeddings)

    return LLMTopKLatentOutput(
        latent=latent,
        ce_loss=result.ce_loss,
        topk_ids=result.topk_ids,
        topk_probs=result.topk_probs,
    )