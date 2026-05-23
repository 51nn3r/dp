"""Manual demo of Actor + OMI critic + ImaginationRunner.

Runs a 4-step latent imagination starting from a random state, with frozen
plan/result latents (mimicking 'real trace as background'). Actor picks cell
each step, WM transitions, RM scores reward. Then trains OMI on MC discounted
returns over the imagined phi-rewards and trains Actor via REINFORCE.

Usage:
    python scripts/demo_imagination.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import torch
from torch.nn import functional as F

from dreamer.actor import Actor  # noqa: E402
from dreamer.imagination import ImaginationRunner  # noqa: E402
from dreamer.latent.base import LatentSpace, LatentSpec, LatentState  # noqa: E402
from dreamer.omi_critic import OMICritic  # noqa: E402
from dreamer.world_model import (  # noqa: E402
    ContinuePredictor,
    LatentTransitionModel,
    RewardPredictor,
    WorldModel,
)


GAMMA = 0.95


class StubLatentSpace(LatentSpace):
    """Minimal LatentSpace stub — only encode_cell + initial_memory needed for imagination."""

    def __init__(self, spec: LatentSpec):
        super().__init__()
        self._spec = spec
        self.initial_memory_tokens = torch.nn.Parameter(
            torch.randn(spec.memory_steps, spec.depth) * 0.02,
        )
        self.cell_indicator_proj = torch.nn.Linear(spec.n_cells, spec.depth)

    @property
    def spec(self) -> LatentSpec:
        return self._spec

    def initial_memory(self) -> torch.Tensor:
        return self.initial_memory_tokens

    def encode_cell(self, cell_idx: int) -> torch.Tensor:
        one_hot = torch.zeros(self._spec.n_cells)
        one_hot[cell_idx] = 1.0
        return self.cell_indicator_proj(one_hot).unsqueeze(0)


def print_section(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def build_spec() -> LatentSpec:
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


def random_state(spec: LatentSpec) -> LatentState:
    z = torch.randn(spec.local_context_size, spec.depth)
    h = torch.randn(spec.memory_steps, spec.depth)
    z_mask = torch.ones(spec.local_context_size, dtype=torch.bool)
    h_mask = torch.ones(spec.memory_steps, dtype=torch.bool)
    global_state = z.mean(dim=0)
    cells = torch.randn(spec.n_cells, spec.depth)

    return LatentState(
        z=z, h=h, z_mask=z_mask, h_mask=h_mask,
        global_state=global_state, cells=cells,
    )


def mc_returns(rewards: list[torch.Tensor], gamma: float) -> list[torch.Tensor]:
    # G_t = sum_{k>=t} gamma^{k-t} * r_k, computed by reverse accumulation
    returns: list[torch.Tensor] = []
    running = torch.zeros(())
    for r in reversed(rewards):
        running = r + gamma * running
        returns.append(running.clone())
    returns.reverse()
    return returns


def demo_imagination_shapes() -> None:
    print_section("Imagination — shapes and reward stream")
    spec = build_spec()
    wm = WorldModel(
        transition=LatentTransitionModel(spec, attention_layers=2, attention_heads=4),
        reward_predictor=RewardPredictor(spec, hidden_dim=64),
        continue_predictor=ContinuePredictor(spec, hidden_dim=64),
    )
    latent_space = StubLatentSpace(spec)
    actor = Actor(spec)
    runner = ImaginationRunner(world_model=wm, latent_space=latent_space)

    start = random_state(spec)
    # plan/result latents from "real trace" — here just random
    plan_latents = [torch.randn(spec.plan_steps, spec.depth) for _ in range(4)]
    result_latents = [torch.randn(spec.result_steps, spec.depth) for _ in range(4)]

    traj = runner.imagine(
        start_state=start,
        plan_latents=plan_latents,
        result_latents=result_latents,
        actor=actor,
        horizon=4,
        sample=True,
    )

    print(f"horizon         = {len(traj.steps)}")
    for t, step in enumerate(traj.steps):
        print(
            f"  step {t}: cell_idx={step.cell_idx}  "
            f"reward={step.reward.item():+.4f}  "
            f"continue_logit={step.continue_logit.item():+.4f}  "
            f"h.shape={tuple(step.next_state.h.shape)}"
        )


def demo_omi_trains_on_returns() -> None:
    print_section("OMI critic learns G_t over phi-rewards")
    spec = build_spec()
    wm = WorldModel(
        transition=LatentTransitionModel(spec, attention_layers=2, attention_heads=4),
        reward_predictor=RewardPredictor(spec, hidden_dim=64),
        continue_predictor=ContinuePredictor(spec, hidden_dim=64),
    )
    latent_space = StubLatentSpace(spec)
    actor = Actor(spec)
    runner = ImaginationRunner(world_model=wm, latent_space=latent_space)
    omi = OMICritic(spec, hidden_dim=64, attention_layers=2, attention_heads=4)

    # fixed start + frozen actions so MC returns are stable across epochs
    start = random_state(spec)
    plan_latents = [torch.randn(spec.plan_steps, spec.depth) for _ in range(4)]
    result_latents = [torch.randn(spec.result_steps, spec.depth) for _ in range(4)]

    # imagine once to get target returns (rewards are detached afterwards)
    with torch.no_grad():
        traj_ref = runner.imagine(
            start_state=start,
            plan_latents=plan_latents,
            result_latents=result_latents,
            actor=actor,
            horizon=4,
            sample=False,
        )
    detached_rewards = [s.reward for s in traj_ref.steps]
    returns = mc_returns(detached_rewards, GAMMA)
    print("MC returns G_t  =", [f"{g.item():+.4f}" for g in returns])

    optim = torch.optim.SGD(omi.parameters(), lr=0.05)
    losses = []
    for step_i in range(30):
        optim.zero_grad()
        loss_terms = []
        # OMI inputs are detached → only OMI parameters carry gradients
        for t, s in enumerate(traj_ref.steps):
            v_hat = omi(s.state, s.plan, s.cell_latent, s.result)
            loss_terms.append(F.mse_loss(v_hat, returns[t]))

        loss = torch.stack(loss_terms).mean()
        loss.backward()
        optim.step()
        losses.append(loss.item())

    print(f"loss[ 0]        = {losses[0]:.6f}")
    print(f"loss[15]        = {losses[15]:.6f}")
    print(f"loss[29]        = {losses[29]:.6f}")

    with torch.no_grad():
        v_final = [omi(s.state, s.plan, s.cell_latent, s.result).item() for s in traj_ref.steps]
    print("V̂ after training =", [f"{v:+.4f}" for v in v_final])
    print("(should approach G_t above)")


def demo_actor_reinforce() -> None:
    print_section("Actor learns to pick higher-reward cells (REINFORCE w/ baseline)")
    spec = build_spec()
    wm = WorldModel(
        transition=LatentTransitionModel(spec, attention_layers=2, attention_heads=4),
        reward_predictor=RewardPredictor(spec, hidden_dim=64),
        continue_predictor=ContinuePredictor(spec, hidden_dim=64),
    )
    latent_space = StubLatentSpace(spec)
    actor = Actor(spec)
    omi = OMICritic(spec, hidden_dim=64, attention_layers=2, attention_heads=4)
    runner = ImaginationRunner(world_model=wm, latent_space=latent_space)

    plan_latents = [torch.randn(spec.plan_steps, spec.depth) for _ in range(4)]
    result_latents = [torch.randn(spec.result_steps, spec.depth) for _ in range(4)]
    actor_optim = torch.optim.SGD(actor.parameters(), lr=0.1)

    # bias the WM reward toward cell 0 by patching the cell embedding
    target_cell = 0
    chosen_freq = []
    for epoch in range(20):
        start = random_state(spec)
        # boost cell 0 in the start state so RM happens to reward picking it
        start = LatentState(
            z=start.z, h=start.h, z_mask=start.z_mask, h_mask=start.h_mask,
            global_state=start.global_state,
            cells=start.cells + (10.0 if target_cell == 0 else 0.0) * torch.eye(spec.n_cells, spec.depth)[target_cell],
        )
        traj = runner.imagine(
            start_state=start,
            plan_latents=plan_latents,
            result_latents=result_latents,
            actor=actor,
            horizon=4,
            sample=True,
        )
        rewards = [s.reward.detach() for s in traj.steps]
        returns = mc_returns(rewards, GAMMA)

        actor_optim.zero_grad()
        actor_terms = []
        for t, s in enumerate(traj.steps):
            with torch.no_grad():
                baseline = omi(s.state, s.plan, s.cell_latent, s.result)

            advantage = (returns[t] - baseline).detach()
            log_probs = F.log_softmax(s.cell_logits, dim=-1)
            actor_terms.append(-log_probs[s.cell_idx] * advantage)

        actor_loss = torch.stack(actor_terms).mean()
        actor_loss.backward()
        actor_optim.step()

        chosen_freq.append([s.cell_idx for s in traj.steps])

    last_choices = chosen_freq[-5:]
    print(f"last 5 epochs chose cells (per step):")
    for ch in last_choices:
        print(f"  {ch}")
    flat = [c for ch in last_choices for c in ch]
    print(f"\nshare of target cell {target_cell} over last 5 epochs: {flat.count(target_cell)/len(flat):.2%}")


def main() -> None:
    torch.manual_seed(0)
    demo_imagination_shapes()
    demo_omi_trains_on_returns()
    demo_actor_reinforce()


if __name__ == "__main__":
    main()
