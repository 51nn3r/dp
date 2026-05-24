import random
from collections import deque
from dataclasses import dataclass, field

from dreamer.latent.base import LatentSpace, LatentTrace
from dreamer.traces import EpisodeTrace


class ReplayBuffer:
    """Stores raw EpisodeTrace objects (text + final_score + optional phi).

    Latents are NOT cached here — they get re-encoded each train_step via
    TraceReplayer because LatentSpace parameters are learned and would otherwise drift.
    """

    def __init__(self, capacity: int, rng: random.Random | None = None):
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")

        self._buffer: deque[EpisodeTrace] = deque(maxlen=capacity)
        self._rng = rng if rng is not None else random.Random()

    def add(self, trace: EpisodeTrace) -> None:
        self._buffer.append(trace)

    def clear(self) -> None:
        self._buffer.clear()

    def sample(self, batch_size: int) -> list[EpisodeTrace]:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        if batch_size > len(self._buffer):
            raise ValueError(
                f"requested {batch_size} traces but buffer holds {len(self._buffer)}"
            )

        return self._rng.sample(list(self._buffer), batch_size)

    def iter_epoch(self, batch_size: int):
        # one shuffled pass; drops the partial last batch so every batch is full
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        items = list(self._buffer)
        if len(items) < batch_size:
            return

        self._rng.shuffle(items)
        n_full = len(items) // batch_size
        for i in range(n_full):
            yield items[i * batch_size:(i + 1) * batch_size]

    def __len__(self) -> int:
        return len(self._buffer)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplayBatch:
    traces: list[EpisodeTrace]
    latent_traces: list[LatentTrace]
    metadata: dict = field(default_factory=dict)


class TraceReplayer:
    """Re-encodes raw traces into LatentTraces on every train_step.

    Stateless wrapper around `latent_space.encode_trace`. Lives separately so
    trainer code can swap it out (e.g., batched encoder) without touching the buffer.
    """

    def __init__(self, latent_space: LatentSpace):
        self.latent_space = latent_space

    def encode(self, traces: list[EpisodeTrace]) -> ReplayBatch:
        latent_traces = [self.latent_space.encode_trace(t) for t in traces]

        return ReplayBatch(traces=traces, latent_traces=latent_traces)