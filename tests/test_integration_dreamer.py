import pytest
import torch

from benchmarking.arithmetic import ArithmeticDatasetGenerator
from dreamer.actor import HeuristicCellSelector
from dreamer.env import Env
from dreamer.latent.factory import LatentSpaceFactory
from dreamer.model_factory import DreamerModelFactory
from dreamer.objectives import DreamerLosses, LossWeights
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.replay import ReplayBuffer, TraceReplayer
from dreamer.rollout import DreamerRolloutRunner
from dreamer.scoring import ArithmeticScorer
from dreamer.shapley_targets import ShapleyTargetBuilder
from dreamer.training import ActorCriticTrainer, DreamerTrainer, WorldModelTrainer
from nn.patching.xgb_lora_patcher import XGBLoRAConfig, XGBLoRAPatcher
from nn.providers.local.local_embedding_model import LocalEmbeddingModel
from nn.providers.local.local_model_loader import LocalModelLoader
from nn.providers.local.local_qa_model import LocalQAModel


TINY_LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _fake_shapley(value_fn, n: int) -> dict[int, float]:
    return {i: 1.0 for i in range(n)}


def _try_load_bundle():
    try:
        return LocalModelLoader().load_causal_lm(
            TINY_LLAMA, device="cpu", dtype="float32",
        )
    except Exception as exc:
        pytest.skip(f"tiny Llama unavailable (no network or cache): {exc}")


def _latent_space_config(embedding_dim: int) -> dict:
    return {
        "type": "hybrid_attention",
        "embedding_dim": embedding_dim,
        "depth": 16,
        "n_cells": 2,
        "local_context_size": 6,
        "transition_context_size": 6,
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


def test_full_pipeline_with_tiny_llm_and_xgb_lora():
    torch.manual_seed(0)
    bundle = _try_load_bundle()

    patcher = XGBLoRAPatcher()
    patcher.apply(bundle.model, XGBLoRAConfig(
        rank=2, target_modules=("q_proj", "v_proj"),
    ))

    try:
        qa_model = LocalQAModel(bundle, default_max_new_tokens=4)
        embedding_model = LocalEmbeddingModel(bundle, pooling="mean", max_length=32)

        config = {
            "latent_space": _latent_space_config(embedding_model.embedding_dim),
            "world_model": {"attention_layers": 1, "attention_heads": 4},
            "actor": {"type": "latent_reasoning"},
            "critic": {"credit_depth": 4},
        }
        components = DreamerModelFactory(
            LatentSpaceFactory(embedding_model=embedding_model),
        ).build(config)

        env = Env(n_cells=2, max_steps=2)
        scorer = ArithmeticScorer()

        rollout_runner = DreamerRolloutRunner(
            env=env,
            planner_qa_model=qa_model,
            result_qa_model=qa_model,
            cell_selector=HeuristicCellSelector(mode="first_empty"),
            planner_prompt_builder=PlannerPromptBuilder(),
            result_prompt_builder=ResultPromptBuilder(),
            scorer=scorer,
        )
        replay_buffer = ReplayBuffer(capacity=4)
        trace_replayer = TraceReplayer(
            planner_qa_model=qa_model,
            result_qa_model=qa_model,
            cell_selector=components.actor.cell_selector,
            planner_prompt_builder=PlannerPromptBuilder(),
            result_prompt_builder=ResultPromptBuilder(),
            latent_space=components.latent_space,
            max_new_tokens=4,
            top_k=8,
        )
        target_builder = ShapleyTargetBuilder(
            latent_space=components.latent_space,
            world_model=components.world_model,
            scorer=scorer,
            step_estimator=_fake_shapley,
        )
        losses = DreamerLosses(LossWeights())

        wm_params = (
            list(components.latent_space.parameters())
            + list(components.world_model.parameters())
        )
        ac_params = (
            list(components.actor.parameters())
            + list(components.value_critic.parameters())
            + list(components.omi_critic.parameters())
        )

        trainer = DreamerTrainer(
            rollout_runner=rollout_runner,
            replay_buffer=replay_buffer,
            trace_replayer=trace_replayer,
            components=components,
            scorer=scorer,
            target_builder=target_builder,
            losses=losses,
            world_model_trainer=WorldModelTrainer(
                world_model=components.world_model,
                latent_space=components.latent_space,
                losses=losses,
                optimizer=torch.optim.Adam(wm_params, lr=1e-3),
            ),
            actor_critic_trainer=ActorCriticTrainer(
                components=components,
                losses=losses,
                target_builder=target_builder,
                optimizer=torch.optim.Adam(ac_params, lr=1e-3),
            ),
            batch_size=1,
        )

        examples = ArithmeticDatasetGenerator(seed=0).generate(2)
        metrics = trainer.train_step(examples[0].query)

        assert "rollout_score" in metrics
        assert "world_model" in metrics
        assert "actor_critic" in metrics
        assert "total_loss" in metrics["world_model"]
        assert "total_loss" in metrics["actor_critic"]
    finally:
        patcher.remove(bundle.model)