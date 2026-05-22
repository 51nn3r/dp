from dreamer.latent.base import LatentSpace
from dreamer.latent.features import ArithmeticFeatureExtractor, SequenceItemBuilder
from dreamer.latent.hybrid_attention_latent import HybridAttentionLatentSpace
from dreamer.latent.windowing import WindowingConfig, WindowingFactory
from nn.interfaces.embedding_model import EmbeddingModel


class LatentSpaceFactory:
    _STRATEGY_COMPAT: dict[str, set[str]] = {
        "hybrid_attention": {"uniform", "word", "sentence", "arithmetic"},
    }

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        feature_extractor: ArithmeticFeatureExtractor | None = None,
        sequence_item_builder: SequenceItemBuilder | None = None,
        windowing_factory: WindowingFactory | None = None,
    ):
        self.embedding_model = embedding_model
        self.feature_extractor = feature_extractor or ArithmeticFeatureExtractor()
        self.sequence_item_builder = sequence_item_builder or SequenceItemBuilder()
        self.windowing_factory = windowing_factory or WindowingFactory()

    def build(self, config: dict) -> LatentSpace:
        space_type = config["type"]

        windowing_cfg = self.windowing_factory.build_config(config["windowing"])
        self._check_strategy_compat(space_type, windowing_cfg.strategy)
        strategy = self.windowing_factory.build_strategy(windowing_cfg.strategy)

        if space_type == "hybrid_attention":
            return self._build_hybrid(config, windowing_cfg, strategy)

        raise ValueError(f"unknown latent space type: {space_type!r}")

    def _build_hybrid(
        self,
        config: dict,
        windowing_cfg: WindowingConfig,
        strategy,
    ) -> HybridAttentionLatentSpace:
        if self.embedding_model is None:
            raise ValueError("hybrid_attention latent space requires embedding_model")

        return HybridAttentionLatentSpace(
            embedding_model=self.embedding_model,
            feature_extractor=self.feature_extractor,
            sequence_item_builder=self.sequence_item_builder,
            window_strategy=strategy,
            query_spec=windowing_cfg.query,
            cell_spec=windowing_cfg.cell,
            plan_spec=windowing_cfg.plan,
            result_spec=windowing_cfg.result,
            embedding_dim=config["embedding_dim"],
            depth=config["depth"],
            n_cells=config["n_cells"],
            local_context_size=config["local_context_size"],
            transition_context_size=config["transition_context_size"],
            attention_layers=config.get("attention_layers", 2),
            attention_heads=config.get("attention_heads", 4),
            dropout=config.get("dropout", 0.0),
        )

    def _check_strategy_compat(self, space_type: str, strategy_name: str) -> None:
        if space_type not in self._STRATEGY_COMPAT:
            raise ValueError(f"unknown latent space type: {space_type!r}")
        if strategy_name not in self._STRATEGY_COMPAT[space_type]:
            supported = sorted(self._STRATEGY_COMPAT[space_type])
            raise ValueError(
                f"window strategy {strategy_name!r} is not supported by {space_type}; "
                f"supported: {supported}"
            )