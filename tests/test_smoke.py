import torch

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
from nn.providers.local.local_qa_model import LocalQAModel
from nn.schemas.generation import GenerationRequest, GenerationResult


EMBEDDING_DIM = 8
DEPTH = 32
VOCAB_SIZE = 16
TOPK = 4


class _FakeEmbeddingModel:
    def __init__(self, embedding_dim: int = EMBEDDING_DIM, seed: int = 0):
        self.embedding_dim = embedding_dim
        self._gen = torch.Generator().manual_seed(seed)

    def embed(self, texts: list[str]) -> torch.Tensor:
        return torch.randn(len(texts), self.embedding_dim, generator=self._gen)


class _FakeQAModel(LocalQAModel):
    def __init__(
        self,
        answer_text: str = "1",
        vocab_size: int = VOCAB_SIZE,
        topk: int = TOPK,
        seed: int = 0,
    ):
        self.answer_text = answer_text
        self.vocab_size = vocab_size
        self.topk = topk
        self._gen = torch.Generator().manual_seed(seed)

    def answer(self, question: str, context: str | None = None) -> str:
        return self.answer_text

    def generate(self, request: GenerationRequest) -> GenerationResult:
        n_tokens = max(1, request.max_new_tokens)
        k = request.top_k or self.topk
        logits = torch.randn(n_tokens, self.vocab_size, generator=self._gen)
        topk_logits, topk_ids = logits.topk(k=k, dim=-1)
        topk_probs = torch.softmax(topk_logits, dim=-1)

        return GenerationResult(
            text=self.answer_text,
            token_ids=list(range(n_tokens)),
            logits=logits,
            topk_ids=topk_ids,
            topk_probs=topk_probs,
            topk_logits=topk_logits,
        )


def _fake_shapley(value_fn, n: int) -> dict[int, float]:
    return {i: 1.0 for i in range(n)}


def _latent_space_config() -> dict:
    return {
        "type": "hybrid_attention",
        "embedding_dim": EMBEDDING_DIM,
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


def _build_components(embedding_model):
    config = {
        "latent_space": _latent_space_config(),
        "world_model": {"attention_layers": 1, "attention_heads": 4},
        "actor": {"type": "latent_reasoning"},
        "critic": {"credit_depth": 4},
    }
    factory = DreamerModelFactory(LatentSpaceFactory(embedding_model=embedding_model))

    return factory.build(config), config


def test_dreamer_train_step_smoke():
    torch.manual_seed(0)
    embedding_model = _FakeEmbeddingModel()
    planner_qa = _FakeQAModel(answer_text="add 1 and 2", seed=1)
    result_qa = _FakeQAModel(answer_text="3", seed=2)

    components, _ = _build_components(embedding_model)
    spec = components.latent_space.spec

    env = Env(n_cells=spec.n_cells, max_steps=2)
    cell_selector = HeuristicCellSelector(mode="first_empty")
    scorer = ArithmeticScorer()

    rollout_runner = DreamerRolloutRunner(
        env=env,
        planner_qa_model=planner_qa,
        result_qa_model=result_qa,
        cell_selector=cell_selector,
        planner_prompt_builder=PlannerPromptBuilder(),
        result_prompt_builder=ResultPromptBuilder(),
        scorer=scorer,
    )

    replay_buffer = ReplayBuffer(capacity=4)
    trace_replayer = TraceReplayer(
        planner_qa_model=planner_qa,
        result_qa_model=result_qa,
        cell_selector=components.actor.cell_selector,
        planner_prompt_builder=PlannerPromptBuilder(),
        result_prompt_builder=ResultPromptBuilder(),
        latent_space=components.latent_space,
        max_new_tokens=4,
        top_k=TOPK,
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

    wm_trainer = WorldModelTrainer(
        world_model=components.world_model,
        latent_space=components.latent_space,
        losses=losses,
        optimizer=torch.optim.Adam(wm_params, lr=1e-3),
    )
    ac_trainer = ActorCriticTrainer(
        components=components,
        losses=losses,
        target_builder=target_builder,
        optimizer=torch.optim.Adam(ac_params, lr=1e-3),
    )

    trainer = DreamerTrainer(
        rollout_runner=rollout_runner,
        replay_buffer=replay_buffer,
        trace_replayer=trace_replayer,
        components=components,
        scorer=scorer,
        target_builder=target_builder,
        losses=losses,
        world_model_trainer=wm_trainer,
        actor_critic_trainer=ac_trainer,
        batch_size=1,
    )

    metrics = trainer.train_step("1+2")

    assert "rollout_score" in metrics
    assert "world_model" in metrics
    assert "actor_critic" in metrics
    assert "total_loss" in metrics["world_model"]
    assert "total_loss" in metrics["actor_critic"]