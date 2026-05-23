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
        feature_dim: int,
        lm_hidden_size: int,
        lm_head: nn.Module,
        max_out_time_steps: int,
        group_layout: list[tuple[int, int]],
        bert_layers: int = 2,
        bert_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if max_out_time_steps < 1:
            raise ValueError(f"max_out_time_steps must be >= 1, got {max_out_time_steps}")
        if not group_layout:
            raise ValueError("group_layout must be non-empty")

        self.item_type_head = nn.Linear(depth, num_item_types)
        self.feature_head = nn.Linear(depth, feature_dim)
        self.mask_head = nn.Linear(depth, 1)
        self.max_out_time_steps = max_out_time_steps
        self.group_layout = tuple(group_layout)
        # per-position Linear: each output BPE position has its own unfold from a slot.
        # group reconstruction sums per-position outputs across slots in the group.
        self.position_unfolders = nn.ModuleList([
            nn.Linear(depth, depth) for _ in range(max_out_time_steps)
        ])
        self.text_bert = AttentionStack(
            depth=depth,
            n_layers=bert_layers,
            n_heads=bert_heads,
            dropout=dropout,
        )
        self.lm_proj = nn.Linear(depth, lm_hidden_size)
        # lm_head is tied to the LLM's output embedding; passed in frozen
        self.lm_head = lm_head

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> StateReconstruction:
        # sequence: [B, L_max, D]; mask: [B, L_max] (used for non-text heads only)
        b, l, d = sequence.shape
        m = self.max_out_time_steps

        # expand every slot to M positions via per-position Linears
        unfolded = torch.stack(
            [head(sequence) for head in self.position_unfolders],
            dim=2,
        )  # [B, L_max, M, D]
        # group sum-pool: combine slots that belong to the same item (query, cell_i)
        group_feats = torch.stack(
            [unfolded[:, start:start + length, :, :].sum(dim=1) for start, length in self.group_layout],
            dim=1,
        )  # [B, n_groups, M, D]
        n_g = group_feats.shape[1]

        bert_in = group_feats.reshape(b * n_g, m, d)
        # no attention mask inside BERT: all M positions are valid; loss-side
        # ignore_index=-100 trims gradient to the real BPE prefix per item
        full_mask = torch.ones(b * n_g, m, dtype=torch.bool, device=sequence.device)
        bert_out = self.text_bert(bert_in, full_mask)  # [B*n_groups, M, D]
        proj = self.lm_proj(bert_out)                  # [B*n_groups, M, H]
        # cast proj to lm_head dtype (LLM is often fp16, reconstructor is fp32)
        lm_dtype = next(self.lm_head.parameters()).dtype
        logits = self.lm_head(proj.to(lm_dtype))       # [B*n_groups, M, V]
        text_token_logits = logits.reshape(b, n_g, m, logits.shape[-1])

        return StateReconstruction(
            item_type_logits=self.item_type_head(sequence),
            text_token_logits=text_token_logits,
            feature_reco=self.feature_head(sequence),
            mask_logits=self.mask_head(sequence).squeeze(-1),
        )