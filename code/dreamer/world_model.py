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
        state: LatentState,
        plan: torch.Tensor,
        cell: torch.Tensor,
        result: torch.Tensor,
    ) -> LatentState:
        device = state.z.device
        T_h = self.spec.memory_steps
        T_z = self.spec.local_context_size
        # full input = memory + observation + action components (raw plan/cell/result)
        plan_mask = torch.ones(plan.shape[0], dtype=torch.bool, device=device)
        cell_mask = torch.ones(cell.shape[0], dtype=torch.bool, device=device)
        result_mask = torch.ones(result.shape[0], dtype=torch.bool, device=device)
        inp = torch.cat([state.h, state.z, plan, cell, result], dim=0).unsqueeze(0)
        inp_mask = torch.cat(
            [state.h_mask, state.z_mask, plan_mask, cell_mask, result_mask], dim=0,
        ).unsqueeze(0)
        encoded = self.transition(inp, inp_mask).squeeze(0)
        # split into next memory + next observation latent
        next_h = encoded[:T_h]
        next_z = encoded[T_h:T_h + T_z]
        next_global_state = self.global_pooler(
            next_z.unsqueeze(0), state.z_mask.unsqueeze(0),
        ).squeeze(0)
        next_cells = self._extract_cells(next_z)

        return LatentState(
            z=next_z,
            h=next_h,
            z_mask=state.z_mask,
            h_mask=state.h_mask,
            global_state=next_global_state,
            cells=next_cells,
        )

    def _extract_cells(self, z: torch.Tensor) -> torch.Tensor:
        T_q = self.spec.query_steps
        T_c = self.spec.cell_steps
        C = self.spec.n_cells
        cell_tokens = z[T_q:T_q + C * T_c].reshape(C, T_c, self.spec.depth)
        cell_mask = torch.ones(C, T_c, dtype=torch.bool, device=z.device)

        return self.cell_pooler(cell_tokens, cell_mask)


class RewardPredictor(nn.Module):
    """RM(z_t, a_t) → phi[t]: pre-transition reward head.

    Pools the full (memory + observation + plan + cell + result) sequence into
    a single vector, then maps it to a scalar. Trained to match Shapley phi.
    """

    def __init__(self, spec: LatentSpec, hidden_dim: int = 128):
        super().__init__()
        self.spec = spec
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
        pooled = self.pooler(seq, seq_mask).squeeze(0)

        return self.head(pooled).squeeze(-1)


class ContinuePredictor(nn.Module):
    """Continue head: BCE-trained predictor of episode continuation from next_state."""

    def __init__(self, spec: LatentSpec, hidden_dim: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(spec.depth, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, next_state: LatentState) -> torch.Tensor:
        return self.head(next_state.global_state).squeeze(-1)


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
        state: LatentState,
        plan: torch.Tensor,
        cell: torch.Tensor,
        result: torch.Tensor,
    ) -> tuple[LatentState, torch.Tensor, torch.Tensor]:
        # reward depends on (state_t, action) — read BEFORE transition
        reward = self.reward_predictor(state, plan, cell, result)
        # transition produces next_state (with carried memory)
        next_state = self.transition(state, plan, cell, result)
        # continue depends on next_state — read AFTER transition
        continue_logit = self.continue_predictor(next_state)

        return next_state, reward, continue_logit