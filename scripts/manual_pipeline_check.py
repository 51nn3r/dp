"""Manual end-to-end check of the Dreamer + XGBLoRA + LLM pipeline.

Runs each training phase in isolation, prints metrics and verifies that the
relevant parameters actually changed. Intended for human review.

Usage:
    python scripts/manual_pipeline_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import torch  # noqa: E402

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


def banner(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def snapshot(named_params) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in named_params}


def changed_summary(name: str, before: dict[str, torch.Tensor], after_named) -> None:
    after = dict(after_named)
    diffs = [((after[n].detach() - b).abs().max().item(), n) for n, b in before.items()]
    diffs.sort(reverse=True)
    top_diff, top_name = diffs[0]
    mark = "OK" if top_diff > 0 else "NO CHANGE"
    print(f"  [{mark}] {name}: max|Δ| = {top_diff:.6e}  (param: {top_name})")


def fake_shapley(value_fn, n: int) -> dict[int, float]:
    return {i: 1.0 for i in range(n)}


def latent_space_config(embedding_dim: int) -> dict:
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


def main() -> None:
    torch.manual_seed(0)

    banner("Phase 0: Load tiny LLM + apply XGBLoRA")
    bundle = LocalModelLoader().load_causal_lm(
        TINY_LLAMA, device="cpu", dtype="float32",
    )
    total_params = sum(p.numel() for p in bundle.model.parameters())
    print(f"  model: {TINY_LLAMA}")
    print(f"  hidden_size = {bundle.model.config.hidden_size}, "
          f"num_layers = {bundle.model.config.num_hidden_layers}")
    print(f"  total LLM params: {total_params:,}")

    patcher = XGBLoRAPatcher()
    patcher.apply(bundle.model, XGBLoRAConfig(rank=2, target_modules=("q_proj", "v_proj")))
    trainable = patcher.trainable_parameters(bundle.model)
    print(f"  XGBLoRA applied (rank=2, target=q_proj,v_proj)")
    print(f"  trainable LoRA params: {sum(p.numel() for p in trainable):,}")

    banner("Phase 1: Build Dreamer components")
    qa_model = LocalQAModel(bundle, default_max_new_tokens=4)
    embedding_model = LocalEmbeddingModel(bundle, pooling="mean", max_length=32)
    components = DreamerModelFactory(
        LatentSpaceFactory(embedding_model=embedding_model),
    ).build({
        "latent_space": latent_space_config(embedding_model.embedding_dim),
        "world_model": {"attention_layers": 1, "attention_heads": 4},
        "actor": {"type": "latent_reasoning"},
    })
    spec = components.latent_space.spec
    print(f"  spec: T_z={spec.local_context_size}, T_h={spec.transition_context_size}, "
          f"D={spec.depth}, C={spec.n_cells}")
    print(f"  components: latent_space, world_model, actor, value_critic, "
          f"omi_critic, omi_composer")

    banner("Phase 2: Discrete rollout (cell-of-thought)")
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
    example = ArithmeticDatasetGenerator(seed=0).generate(1)[0]
    print(f"  query: {example.query!r}, expected answer: {example.answer}")
    trace = rollout_runner.run(example.query)
    print(f"  trace steps: {len(trace.steps)}, "
          f"final_answer={trace.final_answer!r}, final_score={trace.final_score}")
    for i, step in enumerate(trace.steps):
        plan_preview = (step.plan_text or "").strip()[:32]
        result_preview = (step.result_text or "").strip()[:32]
        print(f"    step {i}: cell={step.selected_cell_idx}, "
              f"plan={plan_preview!r}, result={result_preview!r}")

    banner("Phase 3: Replay + latent encoding")
    replay_buffer = ReplayBuffer(capacity=4)
    replay_buffer.add(trace)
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
    batch = trace_replayer.replay([trace])
    latent_trace = batch.latent_traces[0]
    print(f"  ReplayBatch: traces={len(batch.traces)}, latent_traces={len(batch.latent_traces)}")
    print(f"  latent step[0]: prev_state.z={tuple(latent_trace.steps[0].prev_state.z.shape)}, "
          f"h={tuple(latent_trace.steps[0].h.shape)}, "
          f"plan={tuple(latent_trace.steps[0].plan.shape)}, "
          f"selected_cell={tuple(latent_trace.steps[0].selected_cell.shape)}, "
          f"result={tuple(latent_trace.steps[0].result.shape)}")
    print(f"  per-step plan logits shape: "
          f"{tuple(batch.plan_logits[0][0].shape) if batch.plan_logits[0] else 'empty'}")
    print(f"  per-step actor logits shape: "
          f"{tuple(batch.actor_logits[0][0].shape) if batch.actor_logits[0] else 'empty'}")

    banner("Phase 4: Shapley targets")
    target_builder = ShapleyTargetBuilder(
        latent_space=components.latent_space,
        world_model=components.world_model,
        scorer=scorer,
        step_estimator=fake_shapley,
    )
    targets = target_builder.build(trace)
    print(f"  step_values = {targets.step_values.tolist()}")

    banner("Phase 5: WorldModelTrainer.train_step")
    losses = DreamerLosses(LossWeights())
    wm_params = (
        list(components.latent_space.parameters())
        + list(components.world_model.parameters())
    )
    wm_trainer = WorldModelTrainer(
        world_model=components.world_model,
        latent_space=components.latent_space,
        losses=losses,
        optimizer=torch.optim.Adam(wm_params, lr=1e-3),
    )
    wm_before = snapshot(components.world_model.named_parameters())
    wm_metrics = wm_trainer.train_step(batch)
    print(f"  metrics: {wm_metrics}")
    changed_summary("world_model", wm_before, components.world_model.named_parameters())

    banner("Phase 6: ActorCriticTrainer.train_step")
    ac_params = (
        list(components.actor.parameters())
        + list(components.value_critic.parameters())
        + list(components.omi_critic.parameters())
    )
    ac_trainer = ActorCriticTrainer(
        components=components,
        losses=losses,
        target_builder=target_builder,
        optimizer=torch.optim.Adam(ac_params, lr=1e-3),
    )
    value_before = snapshot(components.value_critic.named_parameters())
    omi_before = snapshot(components.omi_critic.named_parameters())
    actor_before = snapshot(components.actor.named_parameters())
    ac_metrics = ac_trainer.train_step(batch)
    print(f"  metrics: {ac_metrics}")
    changed_summary("value_critic", value_before, components.value_critic.named_parameters())
    changed_summary("omi_critic", omi_before, components.omi_critic.named_parameters())
    changed_summary("actor", actor_before, components.actor.named_parameters())

    banner("Phase 7: LLMTraceGradientTrainer.train_step")
    plan_projector = SoftTokenLatentProjector(
        input_dim=bundle.model.config.hidden_size, depth=DEPTH, output_steps=PLAN_STEPS,
    )
    result_projector = SoftTokenLatentProjector(
        input_dim=bundle.model.config.hidden_size, depth=DEPTH, output_steps=RESULT_STEPS,
    )
    plan_generator = LLMTopKPlanGenerator(qa_model=qa_model, projector=plan_projector, top_k=TOP_K)
    result_generator = LLMTopKResultGenerator(qa_model=qa_model, projector=result_projector, top_k=TOP_K)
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
    lora_b_named = [(n, p) for n, p in bundle.model.named_parameters() if "lora_b" in n]
    lora_b_before = snapshot(lora_b_named)
    plan_proj_before = snapshot(plan_projector.named_parameters())
    omi_before_llm = snapshot(components.omi_critic.named_parameters())
    llm_metrics = llm_trainer.train_step(batch.traces, batch.latent_traces)
    print(f"  metrics: {llm_metrics}")
    changed_summary("lora_b (XGBLoRA)", lora_b_before,
                    [(n, p) for n, p in bundle.model.named_parameters() if "lora_b" in n])
    changed_summary("plan_projector", plan_proj_before, plan_projector.named_parameters())
    changed_summary("omi_critic (must NOT change here)",
                    omi_before_llm, components.omi_critic.named_parameters())

    banner("Phase 8: DreamerTrainer.train_step (full end-to-end)")
    full_trainer = DreamerTrainer(
        rollout_runner=rollout_runner,
        replay_buffer=replay_buffer,
        trace_replayer=trace_replayer,
        components=components,
        scorer=scorer,
        target_builder=target_builder,
        losses=losses,
        world_model_trainer=wm_trainer,
        actor_critic_trainer=ac_trainer,
        llm_trace_trainer=llm_trainer,
        batch_size=1,
    )
    example2 = ArithmeticDatasetGenerator(seed=1).generate(1)[0]
    print(f"  query: {example2.query!r}, expected answer: {example2.answer}")
    full_metrics = full_trainer.train_step(example2.query)
    print(f"  rollout_score: {full_metrics['rollout_score']}")
    print(f"  world_model: {full_metrics['world_model']}")
    print(f"  actor_critic: {full_metrics['actor_critic']}")
    print(f"  llm: {full_metrics['llm']}")

    patcher.remove(bundle.model)
    banner("DONE")


if __name__ == "__main__":
    main()