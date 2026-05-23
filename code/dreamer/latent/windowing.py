import re
from dataclasses import dataclass, field

import torch
from torch import nn

from dreamer.latent.features import ArithmeticFeatureExtractor
from dreamer.latent.item_types import ITEM_TYPE_TO_ID, NUM_ITEM_TYPES
from nn.interfaces.embedding_model import EmbeddingModel


_EMPTY_FILLER = "<EMPTY>"


@dataclass(frozen=True, slots=True, kw_only=True)
class WindowSpec:
    output_steps: int
    min_window_size: int

    def __post_init__(self) -> None:
        if self.output_steps < 1:
            raise ValueError(f"output_steps must be >= 1, got {self.output_steps}")
        if self.min_window_size < 1:
            raise ValueError(f"min_window_size must be >= 1, got {self.min_window_size}")


@dataclass(frozen=True, slots=True, kw_only=True)
class TextWindow:
    text: str
    start: int | None = None
    end: int | None = None
    metadata: dict = field(default_factory=dict)


def _even_split_sizes(total: int, parts: int) -> list[int]:
    base = total // parts
    remainder = total % parts

    return [base + (1 if i < remainder else 0) for i in range(parts)]


def _group_atoms(
    atoms: list[str],
    output_steps: int,
    min_window_size: int,
    joiner: str,
) -> list[TextWindow]:
    if not atoms:
        return [TextWindow(text=_EMPTY_FILLER) for _ in range(output_steps)]

    n_atoms = len(atoms)
    max_real_windows = max(1, n_atoms // min_window_size)
    real_count = min(output_steps, max_real_windows)

    sizes = _even_split_sizes(n_atoms, real_count)
    windows: list[TextWindow] = []
    idx = 0
    for size in sizes:
        windows.append(TextWindow(text=joiner.join(atoms[idx:idx + size])))
        idx += size

    windows.extend(TextWindow(text=_EMPTY_FILLER) for _ in range(output_steps - real_count))
    return windows


class WindowSelectionStrategy:
    def split(self, text: str, spec: WindowSpec) -> list[TextWindow]:
        raise NotImplementedError


class UniformWindowStrategy(WindowSelectionStrategy):
    def split(self, text: str, spec: WindowSpec) -> list[TextWindow]:
        n = spec.output_steps
        if not text:
            return [TextWindow(text=_EMPTY_FILLER) for _ in range(n)]

        length = len(text)
        max_real_windows = max(1, length // spec.min_window_size)
        real_count = min(n, max_real_windows)
        sizes = _even_split_sizes(length, real_count)

        windows: list[TextWindow] = []
        pos = 0
        for size in sizes:
            windows.append(TextWindow(text=text[pos:pos + size], start=pos, end=pos + size))
            pos += size

        windows.extend(TextWindow(text=_EMPTY_FILLER) for _ in range(n - real_count))
        return windows


class WordBoundaryWindowStrategy(WindowSelectionStrategy):
    def split(self, text: str, spec: WindowSpec) -> list[TextWindow]:
        return _group_atoms(text.split(), spec.output_steps, spec.min_window_size, joiner=" ")


class SentenceBoundaryWindowStrategy(WindowSelectionStrategy):
    _SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

    def split(self, text: str, spec: WindowSpec) -> list[TextWindow]:
        sentences = [s.strip() for s in self._SPLIT_RE.split(text.strip()) if s.strip()]
        if len(sentences) < spec.output_steps * spec.min_window_size:
            return WordBoundaryWindowStrategy().split(text, spec)

        return _group_atoms(sentences, spec.output_steps, spec.min_window_size, joiner=" ")


class ArithmeticWindowStrategy(WindowSelectionStrategy):
    # Unary +/- attaches to a number only when not preceded by a word char or ')'.
    _NUMBER_RE = re.compile(r"(?:(?<![\w)])[+-])?\d+(?:\.\d+)?")

    def split(self, text: str, spec: WindowSpec) -> list[TextWindow]:
        n = spec.output_steps
        if not text:
            return [TextWindow(text=_EMPTY_FILLER) for _ in range(n)]

        length = len(text)
        max_real_windows = max(1, length // spec.min_window_size)
        real_count = min(n, max_real_windows)
        boundaries = self._pick_boundaries(text, real_count)

        windows: list[TextWindow] = []
        for i in range(real_count):
            start, end = boundaries[i], boundaries[i + 1]
            if start == end:
                windows.append(TextWindow(text=_EMPTY_FILLER))
            else:
                windows.append(TextWindow(text=text[start:end], start=start, end=end))

        windows.extend(TextWindow(text=_EMPTY_FILLER) for _ in range(n - real_count))
        return windows

    def _pick_boundaries(self, text: str, real_count: int) -> list[int]:
        length = len(text)
        forbidden = self._forbidden_positions(text)
        legal = [p for p in range(length + 1) if p not in forbidden]

        boundaries = [0]
        for i in range(1, real_count):
            ideal = i * length // real_count
            lower = boundaries[-1]
            candidates = [p for p in legal if p > lower]
            if not candidates:
                boundaries.append(length)
                continue
            snapped = min(candidates, key=lambda p: (abs(p - ideal), p))
            boundaries.append(snapped)

        boundaries.append(length)
        return boundaries

    def _forbidden_positions(self, text: str) -> set[int]:
        forbidden: set[int] = set()
        for m in self._NUMBER_RE.finditer(text):
            for p in range(m.start() + 1, m.end()):
                forbidden.add(p)

        return forbidden


class WindowedItemEncoder(nn.Module):
    def encode(
        self,
        text: str,
        item_type: str,
        window_spec: WindowSpec,
        cell_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class _PerWindowEmbeddings(nn.Module):
    def __init__(
        self,
        depth: int,
        max_window_steps: int,
        n_cells: int,
        num_item_types: int = NUM_ITEM_TYPES,
    ):
        super().__init__()
        if max_window_steps < 1:
            raise ValueError(f"max_window_steps must be >= 1, got {max_window_steps}")
        if n_cells < 1:
            raise ValueError(f"n_cells must be >= 1, got {n_cells}")

        self.item_type_embedding = nn.Embedding(num_item_types, depth)
        self.window_position_embedding = nn.Embedding(max_window_steps, depth)
        self.cell_position_embedding = nn.Embedding(n_cells, depth)
        self.max_window_steps = max_window_steps

    def forward(
        self,
        projected: torch.Tensor,
        item_type: str,
        cell_idx: int | None,
    ) -> torch.Tensor:
        if item_type not in ITEM_TYPE_TO_ID:
            raise ValueError(f"unknown item_type: {item_type!r}")

        n_windows = projected.shape[0]
        if n_windows > self.max_window_steps:
            raise ValueError(
                f"got {n_windows} windows but max_window_steps={self.max_window_steps}"
            )

        device = projected.device
        item_type_id = torch.as_tensor(ITEM_TYPE_TO_ID[item_type], dtype=torch.long, device=device)
        item_type_emb = self.item_type_embedding(item_type_id)
        window_positions = torch.arange(n_windows, dtype=torch.long, device=device)
        window_pos_emb = self.window_position_embedding(window_positions)
        tokens = projected + item_type_emb.unsqueeze(0) + window_pos_emb

        if cell_idx is not None:
            cell_emb = self.cell_position_embedding(
                torch.as_tensor(cell_idx, dtype=torch.long, device=device)
            )
            tokens = tokens + cell_emb.unsqueeze(0)

        return tokens


def embed_texts(
    embedding_model: EmbeddingModel,
    texts: list[str],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    embeddings = embedding_model.embed(texts)
    if isinstance(embeddings, torch.Tensor):
        return embeddings.to(device=device, dtype=dtype)

    return torch.as_tensor(embeddings, dtype=dtype, device=device)


class TextWindowedItemEncoder(WindowedItemEncoder):
    def __init__(
        self,
        strategy: WindowSelectionStrategy,
        embedding_model: EmbeddingModel,
        embedding_dim: int,
        depth: int,
        max_window_steps: int,
        n_cells: int,
        num_item_types: int = NUM_ITEM_TYPES,
    ):
        super().__init__()
        self.strategy = strategy
        self.embedding_model = embedding_model
        self.projection = nn.Linear(embedding_dim, depth)
        # LN after projection — bound input scale before attention (raw LLM emb is ~100/ch)
        self.projection_ln = nn.LayerNorm(depth)
        self.per_window = _PerWindowEmbeddings(
            depth=depth,
            max_window_steps=max_window_steps,
            n_cells=n_cells,
            num_item_types=num_item_types,
        )

    def encode(
        self,
        text: str,
        item_type: str,
        window_spec: WindowSpec,
        cell_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        windows = self.strategy.split(text, window_spec)
        device = self.projection.weight.device
        dtype = self.projection.weight.dtype
        text_embs = embed_texts(self.embedding_model, [w.text for w in windows], device, dtype)
        projected = self.projection_ln(self.projection(text_embs))
        tokens = self.per_window(projected, item_type, cell_idx)
        mask = torch.ones(len(windows), dtype=torch.bool, device=device)

        return tokens, mask


class ArithmeticWindowedItemEncoder(WindowedItemEncoder):
    def __init__(
        self,
        strategy: WindowSelectionStrategy,
        feature_extractor: ArithmeticFeatureExtractor,
        feature_dim: int,
        depth: int,
        max_window_steps: int,
        n_cells: int,
        num_item_types: int = NUM_ITEM_TYPES,
    ):
        super().__init__()
        self.strategy = strategy
        self.feature_extractor = feature_extractor
        self.projection = nn.Linear(feature_dim, depth)
        self.projection_ln = nn.LayerNorm(depth)
        self.per_window = _PerWindowEmbeddings(
            depth=depth,
            max_window_steps=max_window_steps,
            n_cells=n_cells,
            num_item_types=num_item_types,
        )

    def encode(
        self,
        text: str,
        item_type: str,
        window_spec: WindowSpec,
        cell_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        windows = self.strategy.split(text, window_spec)
        device = self.projection.weight.device
        dtype = self.projection.weight.dtype
        features = torch.stack([
            self.feature_extractor.extract_text_features(w.text) for w in windows
        ]).to(device=device, dtype=dtype)
        projected = self.projection_ln(self.projection(features))
        tokens = self.per_window(projected, item_type, cell_idx)
        mask = torch.ones(len(windows), dtype=torch.bool, device=device)

        return tokens, mask


class HybridWindowedItemEncoder(WindowedItemEncoder):
    def __init__(
        self,
        strategy: WindowSelectionStrategy,
        embedding_model: EmbeddingModel,
        feature_extractor: ArithmeticFeatureExtractor,
        embedding_dim: int,
        feature_dim: int,
        depth: int,
        max_window_steps: int,
        n_cells: int,
        num_item_types: int = NUM_ITEM_TYPES,
    ):
        super().__init__()
        self.strategy = strategy
        self.embedding_model = embedding_model
        self.feature_extractor = feature_extractor
        self.projection = nn.Linear(embedding_dim + feature_dim, depth)
        self.projection_ln = nn.LayerNorm(depth)
        self.per_window = _PerWindowEmbeddings(
            depth=depth,
            max_window_steps=max_window_steps,
            n_cells=n_cells,
            num_item_types=num_item_types,
        )

    def encode(
        self,
        text: str,
        item_type: str,
        window_spec: WindowSpec,
        cell_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        windows = self.strategy.split(text, window_spec)
        device = self.projection.weight.device
        dtype = self.projection.weight.dtype
        texts = [w.text for w in windows]
        text_embs = embed_texts(self.embedding_model, texts, device, dtype)
        features = torch.stack([
            self.feature_extractor.extract_text_features(t) for t in texts
        ]).to(device=device, dtype=dtype)
        projected = self.projection_ln(self.projection(torch.cat([text_embs, features], dim=-1)))
        tokens = self.per_window(projected, item_type, cell_idx)
        mask = torch.ones(len(windows), dtype=torch.bool, device=device)

        return tokens, mask


@dataclass(frozen=True, slots=True, kw_only=True)
class WindowingConfig:
    strategy: str
    query: WindowSpec
    cell: WindowSpec
    plan: WindowSpec
    result: WindowSpec


class WindowingFactory:
    _STRATEGIES: dict[str, type[WindowSelectionStrategy]] = {
        "uniform": UniformWindowStrategy,
        "word": WordBoundaryWindowStrategy,
        "sentence": SentenceBoundaryWindowStrategy,
        "arithmetic": ArithmeticWindowStrategy,
    }

    def build_strategy(self, name: str) -> WindowSelectionStrategy:
        if name not in self._STRATEGIES:
            raise ValueError(
                f"unknown window strategy: {name!r}; "
                f"supported: {sorted(self._STRATEGIES)}"
            )

        return self._STRATEGIES[name]()

    def build_config(self, config: dict) -> WindowingConfig:
        return WindowingConfig(
            strategy=config["strategy"],
            query=self._build_spec(config["query"]),
            cell=self._build_spec(config["cell"]),
            plan=self._build_spec(config["plan"]),
            result=self._build_spec(config["result"]),
        )

    @staticmethod
    def _build_spec(d: dict) -> WindowSpec:
        return WindowSpec(
            output_steps=d["output_steps"],
            min_window_size=d["min_window_size"],
        )