from dataclasses import dataclass

from dreamer.actor import Actor
from dreamer.latent.base import LatentSpace
from dreamer.latent.factory import LatentSpaceFactory
from dreamer.omi_critic import OMICritic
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
    omi_critic: OMICritic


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

        actor = Actor(spec)

        omi_config = config.get("omi", {})
        omi_critic = OMICritic(
            spec,
            hidden_dim=omi_config.get("hidden_dim", 128),
            attention_layers=omi_config.get("attention_layers", 2),
            attention_heads=omi_config.get("attention_heads", 4),
            dropout=omi_config.get("dropout", 0.0),
        )

        return DreamerComponents(
            latent_space=latent_space,
            world_model=world_model,
            actor=actor,
            omi_critic=omi_critic,
        )