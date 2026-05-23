import torch
from torch import nn

from dreamer.latent.attention import AttentionStack


class SoftTokenLatentProjector(nn.Module):
    def __init__(
        self,
        input_dim: int,
        depth: int,
        output_steps: int,
        attention_layers: int = 1,
        attention_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if output_steps < 1:
            raise ValueError(f"output_steps must be >= 1, got {output_steps}")
        if depth % attention_heads != 0:
            raise ValueError(
                f"depth must be divisible by attention_heads; "
                f"got depth={depth}, attention_heads={attention_heads}"
            )

        self.input_dim = input_dim
        self.depth = depth
        self.output_steps = output_steps
        self.input_proj = nn.Linear(input_dim, depth)
        self.queries = nn.Parameter(torch.randn(output_steps, depth) * 0.02)
        self.attention = AttentionStack(
            depth=depth,
            n_layers=attention_layers,
            n_heads=attention_heads,
            dropout=dropout,
        )

    def forward(self, soft_embeddings: torch.Tensor) -> torch.Tensor:
        if soft_embeddings.dim() != 2:
            raise ValueError(
                f"expected 2D soft_embeddings [T, E], got shape {tuple(soft_embeddings.shape)}"
            )
        if soft_embeddings.shape[0] < 1:
            raise ValueError("soft_embeddings must contain at least one token")
        if soft_embeddings.shape[-1] != self.input_dim:
            raise ValueError(
                f"soft_embeddings last dim must be {self.input_dim}, "
                f"got {soft_embeddings.shape[-1]}"
            )

        # cast LLM-side dtype (e.g. float16) to projector dtype (typically float32)
        soft_embeddings = soft_embeddings.to(self.input_proj.weight.dtype)
        projected = self.input_proj(soft_embeddings)
        device = projected.device
        n_tokens = projected.shape[0]

        combined = torch.cat([projected, self.queries], dim=0).unsqueeze(0)
        mask = torch.ones(
            n_tokens + self.output_steps,
            dtype=torch.bool,
            device=device,
        ).unsqueeze(0)
        encoded = self.attention(combined, mask).squeeze(0)

        return encoded[-self.output_steps:]