"""End-to-end pipeline check for the new Shapley-Dreamer architecture.

Wires the full stack (rollout, real-counterfactual Shapley, replay, WM,
imagination, actor-critic) with a tiny real LLM (tiny-Llama) and runs
several train_steps. Prints metrics and verifies that WM/actor/critic
parameters actually change between steps.

Usage:
    python scripts/manual_pipeline_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import torch

from dreamer.action_scenario_executor import (  # noqa: E402
    SequentialActionScenarioExecutor,
)
from dreamer.actor import HeuristicCellSelector
from dreamer.env import Env
from dreamer.imagination import ImaginationRunner
from dreamer.latent.factory import LatentSpaceFactory
from dreamer.model_factory import DreamerModelFactory
from dreamer.objectives import DreamerLosses, LossWeights
from dreamer.prompts import CommitPromptBuilder, PlannerPromptBuilder, ResultPromptBuilder
from dreamer.real_shapley_targets import RealCounterfactualShapleyTargetBuilder
from dreamer.replay import ReplayBuffer, TraceReplayer
from dreamer.rollout import DreamerRolloutRunner
from dreamer.scoring import ArithmeticScorer
from dreamer.training import (  # noqa: E402
    DreamerTrainer,
    ImaginationActorCriticTrainer,
    WorldModelTrainer,
)
from nn.providers.local.local_embedding_model import LocalEmbeddingModel
from nn.providers.local.local_model_loader import LocalModelLoader
from nn.providers.local.local_qa_model import LocalQAModel
from shapley import ExactShapleyComputor


TINY_LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def print_section(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def latent_config(embedding_dim: int) -> dict:
    return {
        "type": "hybrid_attention",
        "embedding_dim": embedding_dim,
        "depth": 64,
        "n_cells": 2,
        "local_context_size": 6,
        "memory_steps": 4,
        "attention_layers": 1,
        "attention_heads": 4,
        "windowing": {
            "strategy": "arithmetic",
            "query": {"output_steps": 2, "min_window_size": 1},
            "cell": {"output_steps": 2, "min_window_size": 1},
            "plan": {"output_steps": 2, "min_window_size": 1},
            "result": {"output_steps": 2, "min_window_size": 1},
        },
    }


def snapshot_params(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in module.named_parameters()}


def report_param_changes(label: str, before: dict, module: torch.nn.Module) -> int:
    changed = 0
    for name, p in module.named_parameters():
        if not torch.allclose(before[name], p.detach()):
            changed += 1

    total = sum(1 for _ in module.named_parameters())
    print(f"  {label:<14}: {changed}/{total} params updated")
    return changed


def main() -> None:
    torch.manual_seed(0)
    print_section("Loading tiny-Llama + embedding model")
    bundle = LocalModelLoader().load_causal_lm(TINY_LLAMA, device="cpu", dtype="float32")
    embedding_model = LocalEmbeddingModel(bundle, max_length=32)
    qa = LocalQAModel(bundle)

    print_section("Building Dreamer components")
    latent_factory = LatentSpaceFactory(embedding_model=embedding_model)
    components = DreamerModelFactory(latent_factory).build({
        "latent_space": latent_config(embedding_model.embedding_dim),
        "world_model": {"attention_layers": 1, "attention_heads": 4},
        "omi": {"attention_layers": 1, "attention_heads": 4},
    })

    selector = HeuristicCellSelector(mode="first_empty")
    scorer = ArithmeticScorer()
    planner_pb = PlannerPromptBuilder()
    result_pb = ResultPromptBuilder()
    commit_pb = CommitPromptBuilder()

    env = Env(n_cells=2, max_steps=2)
    rollout = DreamerRolloutRunner(
        env=env,
        planner_qa_model=qa,
        result_qa_model=qa,
        commit_qa_model=qa,
        cell_selector=selector,
        planner_prompt_builder=planner_pb,
        result_prompt_builder=result_pb,
        commit_prompt_builder=commit_pb,
        scorer=scorer,
    )
    executor = SequentialActionScenarioExecutor(
        env=env,
        planner_qa_model=qa,
        result_qa_model=qa,
        commit_qa_model=qa,
        cell_selector=selector,
        planner_prompt_builder=planner_pb,
        result_prompt_builder=result_pb,
        commit_prompt_builder=commit_pb,
        scorer=scorer,
    )
    target_builder = RealCounterfactualShapleyTargetBuilder(
        computor=ExactShapleyComputor(), executor=executor,
    )

    replay = ReplayBuffer(capacity=16)
    replayer = TraceReplayer(latent_space=components.latent_space)
    losses = DreamerLosses(LossWeights(reconstruction_loss=0.1))

    wm_params = (
        list(components.world_model.parameters())
        + list(components.latent_space.parameters())
    )
    wm_optim = torch.optim.AdamW(wm_params, lr=1e-3)
    actor_optim = torch.optim.AdamW(components.actor.parameters(), lr=1e-3)
    critic_optim = torch.optim.AdamW(components.omi_critic.parameters(), lr=1e-3)

    wm_trainer = WorldModelTrainer(
        world_model=components.world_model,
        latent_space=components.latent_space,
        losses=losses,
        optimizer=wm_optim,
    )
    runner = ImaginationRunner(
        world_model=components.world_model, latent_space=components.latent_space,
    )
    ac_trainer = ImaginationActorCriticTrainer(
        components=components,
        runner=runner,
        losses=losses,
        actor_optimizer=actor_optim,
        critic_optimizer=critic_optim,
        horizon=2,
        gamma=0.95,
        starts_per_batch=4,
    )
    trainer = DreamerTrainer(
        rollout_runner=rollout,
        replay_buffer=replay,
        trace_replayer=replayer,
        shapley_target_builder=target_builder,
        world_model_trainer=wm_trainer,
        actor_critic_trainer=ac_trainer,
        batch_size=2,
    )

    print_section("Snapshot parameters BEFORE training")
    wm_before = snapshot_params(components.world_model)
    actor_before = snapshot_params(components.actor)
    omi_before = snapshot_params(components.omi_critic)
    latent_before = snapshot_params(components.latent_space)

    print_section("Running 4 train_steps")
    queries = ["3 + 5", "7 + 11", "2 + 9", "4 + 6"]
    for step_i, query in enumerate(queries):
        metrics = trainer.train_step(query)
        print(f"\nstep {step_i}  query={query!r}")
        if metrics.get("skipped"):
            print(f"  skipped (buffer={len(replay)})")
            continue

        print(f"  rollout_score = {metrics['rollout_score']}")
        wm = metrics.get("world_model", {})
        if not wm.get("skipped"):
            print(
                f"  WM:  total={wm['total_loss']:.4f}  "
                f"reward={wm['reward_loss']:.4f}  "
                f"recon={wm['recon_loss']:.4f}"
            )

        ac = metrics.get("actor_critic", {})
        if not ac.get("skipped"):
            print(
                f"  AC:  omi={ac['omi_loss']:.4f}  "
                f"actor={ac['actor_loss']:.4f}  entropy={ac['entropy']:.4f}"
            )

    print_section("Snapshot parameters AFTER training")
    report_param_changes("world_model", wm_before, components.world_model)
    report_param_changes("latent_space", latent_before, components.latent_space)
    report_param_changes("actor", actor_before, components.actor)
    report_param_changes("omi_critic", omi_before, components.omi_critic)


if __name__ == "__main__":
    main()
