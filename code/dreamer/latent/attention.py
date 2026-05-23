import torch
from torch import nn

from dreamer.latent.base import StateReconstruction


class AttentionBlock(nn.Module):
    def __init__(
        self,
        depth: int,
        n_heads: int,
        ff_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        ff_dim = ff_dim if ff_dim is not None else 4 * depth
        self.attention = nn.MultiheadAttention(
            embed_dim=depth,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(depth)
        self.norm2 = nn.LayerNorm(depth)
        self.ff = nn.Sequential(
            nn.Linear(depth, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, depth),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: True at valid positions; nn.MultiheadAttention expects True at padding positions.
        key_padding_mask = ~mask
        attn_out, _ = self.attention(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)

        return self.norm2(x + self.dropout(ff_out))


class AttentionStack(nn.Module):
    def __init__(
        self,
        depth: int,
        n_layers: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            AttentionBlock(depth=depth, n_heads=n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)

        return x


class AttentionPooler(nn.Module):
    def __init__(self, depth: int):
        super().__init__()
        self.score = nn.Linear(depth, 1)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(sequence).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = scores.softmax(dim=-1)

        return (sequence * weights.unsqueeze(-1)).sum(dim=1)


class AttentionSequenceEncoder(nn.Module):
    def __init__(
        self,
        depth: int,
        n_layers: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.stack = AttentionStack(
            depth=depth,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.pooler = AttentionPooler(depth=depth)

    def forward(
        self,
        token_inputs: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.stack(token_inputs, mask)
        global_state = self.pooler(encoded, mask)

        return encoded, global_state


class AttentionSequenceReconstructor(nn.Module):
    def __init__(
        self,
        depth: int,
        num_item_types: int,
        embedding_dim: int,
        feature_dim: int,
    ):
        super().__init__()
        self.item_type_head = nn.Linear(depth, num_item_types)
        self.text_embedding_head = nn.Linear(depth, embedding_dim)
        self.text_embedding_norm = nn.LayerNorm(embedding_dim)
        self.feature_head = nn.Linear(depth, feature_dim)
        self.mask_head = nn.Linear(depth, 1)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> StateReconstruction:
        # LayerNorm on text-embedding output so its scale matches the LN'd target
        text_emb = self.text_embedding_norm(self.text_embedding_head(sequence))
        return StateReconstruction(
            item_type_logits=self.item_type_head(sequence),
            text_embedding_reco=text_emb,
            feature_reco=self.feature_head(sequence),
            mask_logits=self.mask_head(sequence).squeeze(-1),
        )