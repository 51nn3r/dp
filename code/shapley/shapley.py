from collections.abc import Callable
from itertools import combinations
from math import factorial

from .permutations import PermutationStrategy


class ExactShapley:
    def __call__(
        self,
        v: Callable[[tuple[int, ...]], float],
        n_players: int,
    ) -> dict[int, float]:
        if n_players == 0:
            return {}

        # Each subset is queried up to n_players times; cache once.
        cache: dict[tuple[int, ...], float] = {}

        def cached_v(subset: tuple[int, ...]) -> float:
            if subset not in cache:
                cache[subset] = v(subset)

            return cache[subset]

        # Shapley weight |S|! * (n - |S| - 1)! / n! = P(prefix before i is exactly S in a uniform random permutation).
        n_fact = factorial(n_players)
        weights = [
            factorial(size) * factorial(n_players - size - 1) / n_fact
            for size in range(n_players)
        ]
        phi = {i: 0.0 for i in range(n_players)}

        for i in range(n_players):
            others = tuple(j for j in range(n_players) if j != i)
            for size in range(n_players):
                for s in combinations(others, size):
                    s_with_i = tuple(sorted(s + (i,)))
                    phi[i] += weights[size] * (cached_v(s_with_i) - cached_v(s))

        return phi


class MonteCarloShapley:
    def __init__(self, strategy: PermutationStrategy):
        self.strategy = strategy

    def __call__(
        self,
        v: Callable[[tuple[int, ...]], float],
        n_players: int,
    ) -> dict[int, float]:
        if n_players == 0:
            return {}

        phi_sum = {i: 0.0 for i in range(n_players)}
        count = 0

        for perm in self.strategy(n_players):
            prefix: tuple[int, ...] = ()
            v_prefix = v(prefix)
            for player in perm:
                new_prefix = prefix + (player,)
                v_new = v(new_prefix)
                phi_sum[player] += v_new - v_prefix
                prefix = new_prefix
                v_prefix = v_new

            count += 1

        if count == 0:
            return {i: 0.0 for i in range(n_players)}

        return {i: phi_sum[i] / count for i in range(n_players)}


class HierarchicalShapley:
    def __init__(self, n_groups: int):
        self.n_groups = n_groups
        self._exact = ExactShapley()

    def __call__(
        self,
        v: Callable[[tuple[int, ...]], float],
        n_players: int,
    ) -> dict[int, float]:
        return self._recurse(v, tuple(range(n_players)))

    def _recurse(
        self,
        v: Callable[[tuple[int, ...]], float],
        players: tuple[int, ...],
    ) -> dict[int, float]:
        if len(players) == 0:
            return {}

        if len(players) <= self.n_groups:
            # Base case: small enough to run exact Shapley directly on these players.
            def v_local(coalition: tuple[int, ...]) -> float:
                return v(tuple(players[i] for i in coalition))

            local = self._exact(v_local, len(players))
            return {players[i]: local[i] for i in range(len(players))}

        groups = self._split(players)

        # Top-level: each group is a super-player; v(group_coalition) = v(union of leaves).
        def v_group(group_coalition: tuple[int, ...]) -> float:
            return v(tuple(player for group_idx in group_coalition for player in groups[group_idx]))

        group_phi = self._exact(v_group, len(groups))

        # Recurse inside each group, then distribute the group's Shapley proportionally to local Shapley.
        result: dict[int, float] = {}
        for gi, group in enumerate(groups):
            local = self._recurse(v, group)
            total = sum(local.values())
            if total == 0:
                share = group_phi[gi] / len(group)
                for p in group:
                    result[p] = share
            else:
                for p in group:
                    result[p] = group_phi[gi] * (local[p] / total)

        return result

    def _split(self, players: tuple[int, ...]) -> list[tuple[int, ...]]:
        base, extras = divmod(len(players), self.n_groups)
        groups: list[tuple[int, ...]] = []
        idx = 0
        for i in range(self.n_groups):
            size = base + (1 if i < extras else 0)
            groups.append(players[idx:idx + size])
            idx += size

        return groups