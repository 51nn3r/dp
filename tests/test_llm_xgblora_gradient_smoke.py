import pytest
import torch

from dreamer.env import Env
from dreamer.latent.factory import LatentSpaceFactory
from dreamer.llm_actor import LLMTopKPlanGenerator, LLMTopKResultGenerator
from dreamer.llm_latent import SoftTokenLatentProjector
from dreamer.llm_training import LLMTraceGradientTrainer
from dreamer.omi_critic import OMICritic, OMIInputComposer
from dreamer.prompts import PlannerPromptBuilder, ResultPromptBuilder
from dreamer.traces import EpisodeTrace, StepTrace
from nn.patching.xgb_lora_patcher import XGBLoRAConfig, XGBLoRAPatcher
from nn.providers.local.local_embedding_model import LocalEmbeddingModel
from nn.providers.local.local_model_loader import LocalModelLoader
from nn.providers.local.local_qa_model import LocalQAModel


TINY_LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TOP_K = 4
DEPTH = 16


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
            "plan": {"output_steps": 2, "min_window_size": 1},
            "result": {"output_steps": 2, "min_window_size": 1},
        },
    }


def _build_trace_and_latent_trace(latent_space):
    env = Env(n_cells=2, max_steps=2)
    state = env.reset("3 + 5")
    plan_texts = [" add 3 and 5", " keep result"]
    result_texts = [" 8", " 8"]
    cell_idxs = [0, 1]
    steps = []
    for i in range(2):
        next_state = env.step(cell_idxs[i], result_texts[i])
        steps.append(StepTrace(
            prev_state=state,
            plan_text=plan_texts[i],
            selected_cell_idx=cell_idxs[i],
            result_text=result_texts[i],
            next_state=next_state,
        ))
        state = next_state
    trace = EpisodeTrace(
        query="3 + 5",
        steps=steps,
        final_state=state,
        final_answer="8",
        final_score=1.0,
    )
    with torch.no_grad():
        latent_trace = latent_space.encode_trace(trace)
    return trace, latent_trace


def _build_trainer(bundle, qa, llm_params):
    plan_projector = SoftTokenLatentProjector(
        input_dim=bundle.model.config.hidden_size, depth=DEPTH, output_steps=2,
    )
    result_projector = SoftTokenLatentProjector(
        input_dim=bundle.model.config.hidden_size, depth=DEPTH, output_steps=2,
    )
    plan_gen = LLMTopKPlanGenerator(qa_model=qa, projector=plan_projector, top_k=TOP_K)
    result_gen = LLMTopKResultGenerator(qa_model=qa, projector=result_projector, top_k=TOP_K)
    omi_critic = OMICritic(input_dim=4 * DEPTH, hidden_dim=32)
    optim_params = (
        list(llm_params)
        + list(plan_projector.parameters())
        + list(result_projector.parameters())
    )
    optimizer = torch.optim.AdamW(optim_params, lr=1e-3)
    trainer = LLMTraceGradientTrainer(
        plan_generator=plan_gen,
        result_generator=result_gen,
        omi_critic=omi_critic,
        omi_composer=OMIInputComposer(),
        planner_prompt_builder=PlannerPromptBuilder(),
        result_prompt_builder=ResultPromptBuilder(),
        optimizer=optimizer,
    )
    return trainer, omi_critic


def test_llm_trace_gradient_smoke_full_finetune():
    torch.manual_seed(0)
    bundle = _try_load_bundle()
    qa = LocalQAModel(bundle)
    embedding_model = LocalEmbeddingModel(bundle, max_length=32)
    latent_space = LatentSpaceFactory(embedding_model=embedding_model).build(
        _latent_space_config(embedding_model.embedding_dim),
    )
    trace, latent_trace = _build_trace_and_latent_trace(latent_space)

    trainer, omi = _build_trainer(bundle, qa, list(bundle.model.parameters()))
    omi_before = {n: p.detach().clone() for n, p in omi.named_parameters()}

    metrics = trainer.train_step([trace], [latent_trace])

    assert "total_loss" in metrics
    assert torch.isfinite(torch.tensor(metrics["total_loss"]))

    has_llm_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in bundle.model.parameters()
    )
    assert has_llm_grad

    for name, before in omi_before.items():
        after = dict(omi.named_parameters())[name]
        assert torch.allclose(before, after.detach()), f"OMI param {name} changed but should be frozen"


def test_llm_trace_gradient_smoke_xgb_lora():
    torch.manual_seed(0)
    bundle = _try_load_bundle()
    patcher = XGBLoRAPatcher()
    patcher.apply(bundle.model, XGBLoRAConfig(rank=2, target_modules=("q_proj", "v_proj")))
    try:
        qa = LocalQAModel(bundle)
        embedding_model = LocalEmbeddingModel(bundle, max_length=32)
        latent_space = LatentSpaceFactory(embedding_model=embedding_model).build(
            _latent_space_config(embedding_model.embedding_dim),
        )
        trace, latent_trace = _build_trace_and_latent_trace(latent_space)

        lora_params = patcher.trainable_parameters(bundle.model)
        lora_b_params = [p for n, p in bundle.model.named_parameters() if "lora_b" in n]
        lora_b_before = [p.detach().clone() for p in lora_b_params]

        trainer, _ = _build_trainer(bundle, qa, lora_params)
        metrics = trainer.train_step([trace], [latent_trace])

        assert torch.isfinite(torch.tensor(metrics["total_loss"]))

        has_lora_b_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in lora_b_params
        )
        assert has_lora_b_grad

        for before, after in zip(lora_b_before, lora_b_params):
            assert not torch.allclose(before, after.detach()), \
                "lora_b parameter did not change after optimizer.step"
    finally:
        patcher.remove(bundle.model)