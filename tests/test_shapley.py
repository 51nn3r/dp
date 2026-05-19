from collections.abc import Callable

from shapley.permutations import UniformPermutations
from shapley.shapley import ExactShapley, HierarchicalShapley, MonteCarloShapley


def additive_v(weights: list[float]) -> Callable[[tuple[int, ...]], float]:
    def v(coalition: tuple[int, ...]) -> float:
        return sum(weights[i] for i in coalition)

    return v


# Non-symmetric 3-player game with hand-computed Shapley values.
# phi_0 = 1.5, phi_1 = 3.0, phi_2 = 0.5. Sum = 5 = v(N).
KNOWN_GAME = {
    (): 0.0,
    (0,): 1.0, (1,): 2.0, (2,): 0.0,
    (0, 1): 4.0, (0, 2): 1.0, (1, 2): 3.0,
    (0, 1, 2): 5.0,
}
KNOWN_PHI = {0: 1.5, 1: 3.0, 2: 0.5}


def known_v(coalition: tuple[int, ...]) -> float:
    # The known game is set-valued; lookup is order-insensitive.
    return KNOWN_GAME[tuple(sorted(coalition))]


class TestExactShapley:
    def test_empty(self):
        assert ExactShapley()(lambda _: 0.0, n_players=0) == {}

    def test_single_player(self):
        result = ExactShapley()(lambda s: 1.0 if s == (0,) else 0.0, n_players=1)
        assert result == {0: 1.0}

    def test_additive_uniform(self):
        result = ExactShapley()(additive_v([1.0, 1.0, 1.0, 1.0]), n_players=4)
        for i in range(4):
            assert result[i] == 1.0

    def test_additive_weighted(self):
        weights = [0.5, 2.0, -1.0]
        result = ExactShapley()(additive_v(weights), n_players=3)
        for i, w in enumerate(weights):
            assert abs(result[i] - w) < 1e-9

    def test_known_game(self):
        result = ExactShapley()(known_v, n_players=3)
        for i, phi in KNOWN_PHI.items():
            assert abs(result[i] - phi) < 1e-9

    def test_efficiency(self):
        weights = [1.0, 2.0, 3.0, 4.0]
        result = ExactShapley()(additive_v(weights), n_players=4)
        assert abs(sum(result.values()) - sum(weights)) < 1e-9


class TestMonteCarloShapley:
    def test_empty(self):
        mc = MonteCarloShapley(UniformPermutations(n=5, seed=0))
        assert mc(lambda _: 0.0, n_players=0) == {}

    def test_additive_exact_in_one_permutation(self):
        # For additive v, every permutation yields exact marginals.
        mc = MonteCarloShapley(UniformPermutations(n=1, seed=0))
        result = mc(additive_v([1.0, 2.0, 3.0]), n_players=3)
        for i, w in enumerate([1.0, 2.0, 3.0]):
            assert abs(result[i] - w) < 1e-9

    def test_converges_to_exact_on_known_game(self):
        mc = MonteCarloShapley(UniformPermutations(n=5000, seed=0))
        result = mc(known_v, n_players=3)
        for i, phi in KNOWN_PHI.items():
            assert abs(result[i] - phi) < 0.1

    def test_efficiency_per_permutation(self):
        # Each permutation chain sums marginal contributions to v(N) - v(empty).
        # MC average preserves this exactly, regardless of n_perm.
        weights = [1.0, 2.0, 3.0]
        mc = MonteCarloShapley(UniformPermutations(n=7, seed=1))
        result = mc(additive_v(weights), n_players=3)
        assert abs(sum(result.values()) - sum(weights)) < 1e-9


class TestHierarchicalShapley:
    def test_empty(self):
        assert HierarchicalShapley(n_groups=2)(lambda _: 0.0, n_players=0) == {}

    def test_base_case_matches_exact(self):
        # n_players <= n_groups → falls through to exact directly.
        v = known_v
        result = HierarchicalShapley(n_groups=3)(v, n_players=3)
        for i, phi in KNOWN_PHI.items():
            assert abs(result[i] - phi) < 1e-9

    def test_additive_matches_exact_when_split(self):
        # On additive games the hierarchical approximation is exact at any depth.
        weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        result = HierarchicalShapley(n_groups=2)(additive_v(weights), n_players=6)
        for i, w in enumerate(weights):
            assert abs(result[i] - w) < 1e-9

    def test_recursive_split_runs_deeper_than_one_level(self):
        # n_players=8, n_groups=2 → recursion at least 2 levels deep.
        weights = [1.0] * 8
        result = HierarchicalShapley(n_groups=2)(additive_v(weights), n_players=8)
        for i in range(8):
            assert abs(result[i] - 1.0) < 1e-9

    def test_efficiency(self):
        weights = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = HierarchicalShapley(n_groups=2)(additive_v(weights), n_players=5)
        assert abs(sum(result.values()) - sum(weights)) < 1e-9

    def test_uneven_split(self):
        # 7 players, 3 groups → sizes 3, 2, 2.
        weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        result = HierarchicalShapley(n_groups=3)(additive_v(weights), n_players=7)
        for i, w in enumerate(weights):
            assert abs(result[i] - w) < 1e-9