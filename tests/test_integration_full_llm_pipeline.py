import pytest
import torch

from benchmarking.arithmetic import ArithmeticDatasetGenerator
from dreamer.actor import HeuristicCellSelector
from dreamer.env import Env
from dreamer.latent.factory import LatentSpaceFactory
from dreamer.llm_actor import LLMTopKPlanGenerator, LLMTopKResultGenerator
from dreamer.llm_latent import SoftTokenLatentProjector
from dreamer.llm_training import LLMTraceGradientTrainer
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
TOP_K = 4
DEPTH = 16
PLAN_STEPS = 2
RESULT_STEPS = 2


def _fake_shapley(value_fn, n: int) -> dict[int, float]:
    return {i: 1.0 for i in range(n)}


def _try_load_bundle():
    try:
        return LocalModelLoader().load_causal_lm(
            TINY_LLAMA, device="cpu", dtype="float32",
        )
    except Exception as exc:
        pytest.skip(f"tiny Llama unavailable: {exc}")


def _latent_space_config(embedding_dim: int) -> dict:
    return {
        "type": "hybrid_attention",
        "embedding_dim": embedding_dim,
        "depth": DEPTH,
        "n_cells": 2,
        "local_context_size": 6,
        "transition_context_size": 6,
        "attention_layers": 1,
        "attention_heads": 4,
        "windowing": {
            "strategy": "arithmetic",
            "query": {"output_steps": 2, "min_window_size": 1},
            "cell": {"output_steps": 2, "min_window_size": 1},
            "plan": {"output_steps": PLAN_STEPS, "min_window_size": 1},
            "result": {"output_steps": RESULT_STEPS, "min_window_size": 1},
        },
    }


def test_full_dreamer_with_llm_trace_gradient_trainer():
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
            top_k=TOP_K,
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

        plan_projector = SoftTokenLatentProjector(
            input_dim=bundle.model.config.hidden_size,
            depth=DEPTH,
            output_steps=PLAN_STEPS,
        )
        result_projector = SoftTokenLatentProjector(
            input_dim=bundle.model.config.hidden_size,
            depth=DEPTH,
            output_steps=RESULT_STEPS,
        )
        plan_generator = LLMTopKPlanGenerator(
            qa_model=qa_model, projector=plan_projector, top_k=TOP_K,
        )
        result_generator = LLMTopKResultGenerator(
            qa_model=qa_model, projector=result_projector, top_k=TOP_K,
        )

        llm_params = (
            list(patcher.trainable_parameters(bundle.model))
            + list(plan_projector.parameters())
            + list(result_projector.parameters())
        )

        llm_trainer = LLMTraceGradientTrainer(
            plan_generator=plan_generator,
            result_generator=result_generator,
            omi_critic=components.omi_critic,
            omi_composer=components.omi_composer,
            planner_prompt_builder=PlannerPromptBuilder(),
            result_prompt_builder=ResultPromptBuilder(),
            optimizer=torch.optim.AdamW(llm_params, lr=1e-3),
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
            llm_trace_trainer=llm_trainer,
            batch_size=1,
        )

        lora_b_params = [p for n, p in bundle.model.named_parameters() if "lora_b" in n]
        lora_b_before = [p.detach().clone() for p in lora_b_params]
        plan_proj_before = {n: p.detach().clone() for n, p in plan_projector.named_parameters()}

        example = ArithmeticDatasetGenerator(seed=0).generate(1)[0]
        metrics = trainer.train_step(example.query)

        assert "world_model" in metrics
        assert "actor_critic" in metrics
        assert "llm" in metrics

        for section in ("world_model", "actor_critic", "llm"):
            assert "total_loss" in metrics[section]
            assert torch.isfinite(torch.tensor(metrics[section]["total_loss"]))

        assert "omi_loss" in metrics["actor_critic"]
        assert "ce_loss" in metrics["llm"]
        assert "omi_score" in metrics["llm"]

        for before, after in zip(lora_b_before, lora_b_params):
            assert not torch.allclose(before, after.detach()), \
                "lora_b parameter did not change after train_step"

        for name, before in plan_proj_before.items():
            after = dict(plan_projector.named_parameters())[name]
            assert not torch.allclose(before, after.detach()), \
                f"plan projector param {name} did not change"
    finally:
        patcher.remove(bundle.model)