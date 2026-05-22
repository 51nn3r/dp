from dataclasses import dataclass

from dreamer.actor import (
    Actor,
    LatentCellSelector,
    LatentPlanGenerator,
    LatentReasoningActor,
    LatentResultGenerator,
)
from dreamer.critics import ValueCritic
from dreamer.latent.base import LatentSpace
from dreamer.latent.factory import LatentSpaceFactory
from dreamer.omi_critic import OMICritic, OMIInputComposer
from dreamer.world_model import (
    ContinuePredictor,
    LatentTransitionModel,
    RewardPredictor,
    WorldModel,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class DreamerComponents:
    latent_space: LatentSpace
    world_model: WorldModel
    actor: Actor
    value_critic: ValueCritic
    omi_critic: OMICritic
    omi_composer: OMIInputComposer


class DreamerModelFactory:
    def __init__(self, latent_space_factory: LatentSpaceFactory):
        self.latent_space_factory = latent_space_factory

    def build(self, config: dict) -> DreamerComponents:
        latent_space = self.latent_space_factory.build(config["latent_space"])
        spec = latent_space.spec

        wm_config = config.get("world_model", {})
        world_model = WorldModel(
            transition=LatentTransitionModel(
                spec,
                attention_layers=wm_config.get("attention_layers", 2),
                attention_heads=wm_config.get("attention_heads", 4),
                dropout=wm_config.get("dropout", 0.0),
            ),
            reward_predictor=RewardPredictor(
                spec, hidden_dim=wm_config.get("reward_hidden_dim", 128),
            ),
            continue_predictor=ContinuePredictor(
                spec, hidden_dim=wm_config.get("continue_hidden_dim", 128),
            ),
        )

        actor = self._build_actor(spec, config.get("actor", {"type": "latent_reasoning"}))

        critic_config = config.get("critic", {})
        value_critic = ValueCritic(spec, hidden_dim=critic_config.get("value_hidden_dim", 128))

        omi_config = config.get("omi", {})
        omi_critic = OMICritic(
            input_dim=4 * spec.depth,
            hidden_dim=omi_config.get("hidden_dim", 128),
        )
        omi_composer = OMIInputComposer()

        return DreamerComponents(
            latent_space=latent_space,
            world_model=world_model,
            actor=actor,
            value_critic=value_critic,
            omi_critic=omi_critic,
            omi_composer=omi_composer,
        )

    def _build_actor(self, spec, actor_config: dict) -> Actor:
        actor_type = actor_config.get("type", "latent_reasoning")

        if actor_type == "latent_reasoning":
            return self._build_latent_reasoning_actor(spec, actor_config)

        raise ValueError(f"unknown actor type: {actor_type!r}")

    def _build_latent_reasoning_actor(self, spec, actor_config: dict) -> LatentReasoningActor:
        plan_cfg = actor_config.get("plan_generator", {})
        result_cfg = actor_config.get("result_generator", {})
        plan_generator = LatentPlanGenerator(
            spec,
            attention_layers=plan_cfg.get("attention_layers", 1),
            attention_heads=plan_cfg.get("attention_heads", 4),
            dropout=plan_cfg.get("dropout", 0.0),
        )
        cell_selector = LatentCellSelector(spec)
        result_generator = LatentResultGenerator(
            spec,
            attention_layers=result_cfg.get("attention_layers", 1),
            attention_heads=result_cfg.get("attention_heads", 4),
            dropout=result_cfg.get("dropout", 0.0),
        )

        return LatentReasoningActor(
            spec=spec,
            plan_generator=plan_generator,
            cell_selector=cell_selector,
            result_generator=result_generator,
        )