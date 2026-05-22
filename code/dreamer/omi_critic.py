import torch
from torch import nn


class SoftTopKEmbeddingComposer:
    def compose(
        self,
        topk_ids: torch.Tensor,
        topk_probs: torch.Tensor,
        embedding_layer: nn.Module,
    ) -> torch.Tensor:
        embeddings = embedding_layer(topk_ids)
        weighted = embeddings * topk_probs.unsqueeze(-1)

        return weighted.sum(dim=-2)


class OMIInputComposer:
    def compose(
        self,
        plan_embedding: torch.Tensor,
        selected_cell: torch.Tensor,
        result_embedding: torch.Tensor,
        latent_context: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            [
                self._reduce(plan_embedding),
                self._reduce(selected_cell),
                self._reduce(result_embedding),
                self._reduce(latent_context),
            ],
            dim=-1,
        )

    @staticmethod
    def _reduce(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            return x

        return x.mean(dim=0)


class OMICritic(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, omi_input: torch.Tensor) -> torch.Tensor:
        return self.head(omi_input).squeeze(-1)