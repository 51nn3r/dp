import torch
from torch import nn

from dreamer.latent.attention import AttentionPooler, AttentionStack
from dreamer.latent.base import LatentSpec, LatentState


class SoftTopKEmbeddingComposer:
    """Composes top-k token ids + probs into a soft embedding via weighted sum."""

    def compose(
        self,
        topk_ids: torch.Tensor,
        topk_probs: torch.Tensor,
        embedding_layer: nn.Module,
    ) -> torch.Tensor:
        embeddings = embedding_layer(topk_ids)
        weighted = embeddings * topk_probs.unsqueeze(-1)

        return weighted.sum(dim=-2)


class OMICritic(nn.Module):
    """Value/Q critic V̂(state_t, plan, cell, result) → scalar.

    Encodes the full cat([h, z, plan, cell, result]) sequence via a Transformer,
    pools to a single vector, MLP → scalar. Trained to predict MC discounted
    return G_t over phi-rewards (Dreamer-style critic).
    """

    def __init__(
        self,
        spec: LatentSpec,
        hidden_dim: int = 128,
        attention_layers: int = 2,
        attention_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if spec.depth % attention_heads != 0:
            raise ValueError(
                f"depth must be divisible by attention_heads; "
                f"got depth={spec.depth}, attention_heads={attention_heads}"
            )

        self.spec = spec
        self.encoder = AttentionStack(
            depth=spec.depth,
            n_layers=attention_layers,
            n_heads=attention_heads,
            dropout=dropout,
        )
        self.pooler = AttentionPooler(depth=spec.depth)
        self.head = nn.Sequential(
            nn.Linear(spec.depth, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        state: LatentState,
        plan: torch.Tensor,
        cell: torch.Tensor,
        result: torch.Tensor,
    ) -> torch.Tensor:
        device = state.z.device
        plan_mask = torch.ones(plan.shape[0], dtype=torch.bool, device=device)
        cell_mask = torch.ones(cell.shape[0], dtype=torch.bool, device=device)
        result_mask = torch.ones(result.shape[0], dtype=torch.bool, device=device)
        seq = torch.cat([state.h, state.z, plan, cell, result], dim=0).unsqueeze(0)
        seq_mask = torch.cat(
            [state.h_mask, state.z_mask, plan_mask, cell_mask, result_mask], dim=0,
        ).unsqueeze(0)
        encoded = self.encoder(seq, seq_mask)
        pooled = self.pooler(encoded, seq_mask).squeeze(0)

        return self.head(pooled).squeeze(-1)