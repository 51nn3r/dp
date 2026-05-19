import random
from abc import ABC, abstractmethod
from collections.abc import Iterator


class PermutationStrategy(ABC):
    @abstractmethod
    def __call__(self, n_players: int) -> Iterator[tuple[int, ...]]:
        ...


class UniformPermutations(PermutationStrategy):
    def __init__(self, n: int, seed: int | None = None):
        self.n = n
        self.seed = seed

    def __call__(self, n_players: int) -> Iterator[tuple[int, ...]]:
        rng = random.Random(self.seed)
        players = list(range(n_players))
        for _ in range(self.n):
            rng.shuffle(players)
            yield tuple(players)