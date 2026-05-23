"""Manual demo of the new (h_t, z_t)-based WorldModel.

Builds minimal latent state / action tensors directly with torch.randn,
runs WM.forward, checks shapes, verifies that memory is carried step-to-step,
and that reward gradient flows back through the RewardPredictor on a
Shapley-style phi target.

Usage:
    python scripts/demo_world_model.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import torch
from torch.nn import functional as F

from dreamer.latent.base import LatentSpec, LatentState
from dreamer.world_model import (  # noqa: E402
    ContinuePredictor,
    LatentTransitionModel,
    RewardPredictor,
    WorldModel,
)


def print_section(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def build_spec() -> LatentSpec:
    # MVP-sized config from SPEC.md § 1.7
    return LatentSpec(
        local_context_size=12,
        memory_steps=4,
        depth=64,
        n_cells=4,
        num_item_types=5,
        embedding_dim=64,
        feature_dim=4,
        query_steps=4,
        cell_steps=2,
        plan_steps=4,
        result_steps=4,
    )


def build_wm(spec: LatentSpec) -> WorldModel:
    return WorldModel(
        transition=LatentTransitionModel(spec, attention_layers=2, attention_heads=4),
        reward_predictor=RewardPredictor(spec, hidden_dim=64),
        continue_predictor=ContinuePredictor(spec, hidden_dim=64),
    )


def random_state(spec: LatentSpec) -> LatentState:
    z = torch.randn(spec.local_context_size, spec.depth)
    h = torch.randn(spec.memory_steps, spec.depth)
    z_mask = torch.ones(spec.local_context_size, dtype=torch.bool)
    h_mask = torch.ones(spec.memory_steps, dtype=torch.bool)
    global_state = z.mean(dim=0)
    cells = torch.randn(spec.n_cells, spec.depth)

    return LatentState(
        z=z,
        h=h,
        z_mask=z_mask,
        h_mask=h_mask,
        global_state=global_state,
        cells=cells,
    )


def random_action(spec: LatentSpec) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    plan = torch.randn(spec.plan_steps, spec.depth)
    cell = torch.randn(spec.cell_steps, spec.depth)
    result = torch.randn(spec.result_steps, spec.depth)

    return plan, cell, result


def demo_forward_shapes() -> None:
    print_section("WM.forward — shapes")
    spec = build_spec()
    wm = build_wm(spec)
    state = random_state(spec)
    plan, cell, result = random_action(spec)

    next_state, reward, continue_logit = wm(state, plan, cell, result)

    print(f"state.h          = {tuple(state.h.shape)}    (memory_steps, depth)")
    print(f"state.z          = {tuple(state.z.shape)}   (local_context_size, depth)")
    print(f"plan/cell/result = {tuple(plan.shape)} / {tuple(cell.shape)} / {tuple(result.shape)}")
    print(f"next_state.h     = {tuple(next_state.h.shape)}")
    print(f"next_state.z     = {tuple(next_state.z.shape)}")
    print(f"reward           = scalar  ({reward.shape})  → {reward.item():+.4f}")
    print(f"continue_logit   = scalar  ({continue_logit.shape})  → {continue_logit.item():+.4f}")


def demo_memory_carried() -> None:
    print_section("Memory tokens change step-to-step (no reset)")
    spec = build_spec()
    wm = build_wm(spec)
    state = random_state(spec)

    print(f"initial h[:3, :4]:\n{state.h[:3, :4].detach().numpy().round(3)}")

    for t in range(3):
        plan, cell, result = random_action(spec)
        next_state, _, _ = wm(state, plan, cell, result)
        diff = (next_state.h - state.h).abs().mean().item()
        print(f"step {t}: |h_{{t+1}} - h_t|.mean() = {diff:.4f}")
        state = next_state


def demo_reward_gradient_to_phi() -> None:
    print_section("Reward head trains on phi target (gradient flows)")
    spec = build_spec()
    wm = build_wm(spec)
    state = random_state(spec)
    plan, cell, result = random_action(spec)

    # pretend phi[t] = 0.7 was produced by the Shapley executor
    phi_target = torch.tensor(0.7)

    optim = torch.optim.SGD(wm.parameters(), lr=0.1)
    losses = []
    for step in range(20):
        optim.zero_grad()
        reward = wm.reward_predictor(state, plan, cell, result)
        loss = F.mse_loss(reward, phi_target)
        loss.backward()
        optim.step()
        losses.append(loss.item())

    print(f"phi_target            = {phi_target.item():+.4f}")
    print(f"reward at step 0      = predicted before training")
    print(f"loss[ 0]              = {losses[0]:.6f}")
    print(f"loss[10]              = {losses[10]:.6f}")
    print(f"loss[19]              = {losses[19]:.6f}")
    final_reward = wm.reward_predictor(state, plan, cell, result).item()
    print(f"reward after training = {final_reward:+.4f}  (should approach {phi_target.item():+.4f})")


def main() -> None:
    torch.manual_seed(0)
    demo_forward_shapes()
    demo_memory_carried()
    demo_reward_gradient_to_phi()


if __name__ == "__main__":
    main()
