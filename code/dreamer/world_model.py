import torch
from torch import nn

from dreamer.latent.attention import AttentionPooler, AttentionStack
from dreamer.latent.base import LatentSpec, LatentState


class LatentTransitionModel(nn.Module):
    def __init__(
        self,
        spec: LatentSpec,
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
        self.transition = AttentionStack(
            depth=spec.depth,
            n_layers=attention_layers,
            n_heads=attention_heads,
            dropout=dropout,
        )
        self.global_pooler = AttentionPooler(depth=spec.depth)
        self.cell_pooler = AttentionPooler(depth=spec.depth)

    def forward(
        self,
        latent_state: LatentState,
        action: torch.Tensor,
        plan: torch.Tensor,
        result: torch.Tensor,
    ) -> LatentState:
        h, h_mask = self._compose_h(plan, action, result)
        T_z = self.spec.local_context_size

        combined = torch.cat([latent_state.z, h], dim=0).unsqueeze(0)
        combined_mask = torch.cat([latent_state.z_mask, h_mask], dim=0).unsqueeze(0)
        encoded = self.transition(combined, combined_mask).squeeze(0)
        next_z = encoded[:T_z]
        next_h = encoded[T_z:]

        next_global_state = self.global_pooler(
            next_z.unsqueeze(0), latent_state.z_mask.unsqueeze(0),
        ).squeeze(0)
        next_cells = self._extract_cells(next_z)

        return LatentState(
            z=next_z,
            h=next_h,
            z_mask=latent_state.z_mask,
            h_mask=h_mask,
            global_state=next_global_state,
            cells=next_cells,
        )

    def _compose_h(
        self,
        plan: torch.Tensor,
        action: torch.Tensor,
        result: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = plan.device
        h_concat = torch.cat([plan, action, result], dim=0)
        h_mask_concat = torch.cat([
            torch.ones(plan.shape[0], dtype=torch.bool, device=device),
            torch.ones(action.shape[0], dtype=torch.bool, device=device),
            torch.ones(result.shape[0], dtype=torch.bool, device=device),
        ], dim=0)

        T_h = self.spec.transition_context_size
        cur = h_concat.shape[0]
        if cur == T_h:
            return h_concat, h_mask_concat
        if cur > T_h:
            return h_concat[:T_h], h_mask_concat[:T_h]

        n_pad = T_h - cur
        pad_tokens = torch.zeros(
            n_pad, h_concat.shape[1], device=device, dtype=h_concat.dtype,
        )
        pad_mask = torch.zeros(n_pad, dtype=torch.bool, device=device)

        return torch.cat([h_concat, pad_tokens], dim=0), torch.cat([h_mask_concat, pad_mask], dim=0)

    def _extract_cells(self, z: torch.Tensor) -> torch.Tensor:
        T_q = self.spec.query_steps
        T_c = self.spec.cell_steps
        C = self.spec.n_cells
        cell_tokens = z[T_q:T_q + C * T_c].reshape(C, T_c, self.spec.depth)
        cell_mask = torch.ones(C, T_c, dtype=torch.bool, device=z.device)

        return self.cell_pooler(cell_tokens, cell_mask)


class RewardPredictor(nn.Module):
    def __init__(self, spec: LatentSpec, hidden_dim: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(spec.depth, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, latent_state: LatentState) -> torch.Tensor:
        return self.head(latent_state.global_state).squeeze(-1)


class ContinuePredictor(nn.Module):
    def __init__(self, spec: LatentSpec, hidden_dim: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(spec.depth, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, latent_state: LatentState) -> torch.Tensor:
        return self.head(latent_state.global_state).squeeze(-1)


class WorldModel(nn.Module):
    def __init__(
        self,
        transition: LatentTransitionModel,
        reward_predictor: RewardPredictor,
        continue_predictor: ContinuePredictor,
    ):
        super().__init__()
        self.transition = transition
        self.reward_predictor = reward_predictor
        self.continue_predictor = continue_predictor

    def forward(
        self,
        latent_state: LatentState,
        action: torch.Tensor,
        plan: torch.Tensor,
        result: torch.Tensor,
    ) -> tuple[LatentState, torch.Tensor, torch.Tensor]:
        next_state = self.transition(latent_state, action, plan, result)
        reward = self.reward_predictor(next_state)
        continue_logit = self.continue_predictor(next_state)

        return next_state, reward, continue_logit