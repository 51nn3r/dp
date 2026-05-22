import torch
from torch import nn

from dreamer.latent.base import LatentSpec, LatentState


class ValueCritic(nn.Module):
    def __init__(self, spec: LatentSpec, hidden_dim: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(spec.depth, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, latent_state: LatentState) -> torch.Tensor:
        return self.head(latent_state.global_state).squeeze(-1)