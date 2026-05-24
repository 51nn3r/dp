"""Manual demo of the full DreamerTrainer orchestration.

Wires together rollout, executor, Shapley computor, Shapley target builder,
replay buffer, latent space, world model, OMI critic, actor, and the three
trainers (WM / imagination AC / no LLM here). Runs a handful of train_steps
with fake QA models and prints per-step metrics.

Usage:
    python scripts/demo_dreamer_trainer.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import torch

from dreamer.action_scenario_executor import (  # noqa: E402
    SequentialActionScenarioExecutor,
)
from dreamer.actor import ActorDecision, CellSelector, HeuristicCellSelector
from dreamer.env import Env, State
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
from shapley import ExactShapleyComputor


TINY_LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"


class FakePlannerModel:
    def answer(self, prompt: str) -> str:
        return "add the operands"


class FakeResultModel:
    def answer(self, prompt: str) -> str:
        for line in prompt.splitlines():
            if line.startswith("Query: "):
                expr = line[len("Query: "):].strip()
                try:
                    return str(int(eval(expr, {"__builtins__": {}}, {})))
                except Exception:
                    return "0"

        return "0"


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


def main() -> None:
    torch.manual_seed(0)
    print_section("DreamerTrainer — wiring")

    bundle = LocalModelLoader().load_causal_lm(TINY_LLAMA, device="cpu", dtype="float32")
    embedding_model = LocalEmbeddingModel(bundle, max_length=32)

    latent_factory = LatentSpaceFactory(embedding_model=embedding_model)
    components = DreamerModelFactory(latent_factory).build({
        "latent_space": latent_config(embedding_model.embedding_dim),
        "world_model": {"attention_layers": 1, "attention_heads": 4},
        "omi": {"attention_layers": 1, "attention_heads": 4},
    })

    planner = FakePlannerModel()
    result = FakeResultModel()
    selector: CellSelector = HeuristicCellSelector(mode="first_empty")
    scorer = ArithmeticScorer()
    planner_pb = PlannerPromptBuilder()
    result_pb = ResultPromptBuilder()
    commit_pb = CommitPromptBuilder()

    env = Env(n_cells=2, max_steps=2)
    rollout = DreamerRolloutRunner(
        env=env,
        planner_qa_model=planner,
        result_qa_model=result,
        commit_qa_model=result,
        cell_selector=selector,
        planner_prompt_builder=planner_pb,
        result_prompt_builder=result_pb,
        commit_prompt_builder=commit_pb,
        scorer=scorer,
    )
    executor = SequentialActionScenarioExecutor(
        env=env,
        planner_qa_model=planner,
        result_qa_model=result,
        commit_qa_model=result,
        cell_selector=selector,
        planner_prompt_builder=planner_pb,
        result_prompt_builder=result_pb,
        commit_prompt_builder=commit_pb,
        scorer=scorer,
    )
    computor = ExactShapleyComputor()
    target_builder = RealCounterfactualShapleyTargetBuilder(computor=computor, executor=executor)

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

    queries = ["3 + 5", "7 + 11", "2 + 9", "4 + 6", "1 + 8"]

    print_section("DreamerTrainer — train_steps")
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
                f"z={wm['z_loss']:.4f}  reward={wm['reward_loss']:.4f}  "
                f"continue={wm['continue_loss']:.4f}  recon={wm['recon_loss']:.4f}"
            )

        ac = metrics.get("actor_critic", {})
        if not ac.get("skipped"):
            print(
                f"  AC:  omi={ac['omi_loss']:.4f}  "
                f"actor={ac['actor_loss']:.4f}  entropy={ac['entropy']:.4f}"
            )


if __name__ == "__main__":
    main()
