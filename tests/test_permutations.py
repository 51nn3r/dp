from shapley.permutations import UniformPermutations


def test_count_matches_n():
    perms = list(UniformPermutations(n=5, seed=0)(n_players=4))
    assert len(perms) == 5


def test_every_output_is_a_valid_permutation():
    perms = list(UniformPermutations(n=10, seed=0)(n_players=5))
    for p in perms:
        assert sorted(p) == list(range(5))


def test_same_seed_is_reproducible():
    a = list(UniformPermutations(n=10, seed=42)(n_players=5))
    b = list(UniformPermutations(n=10, seed=42)(n_players=5))
    assert a == b


def test_different_seeds_differ():
    a = list(UniformPermutations(n=10, seed=0)(n_players=5))
    b = list(UniformPermutations(n=10, seed=1)(n_players=5))
    assert a != b


def test_zero_players_yields_empty_tuples():
    perms = list(UniformPermutations(n=3, seed=0)(n_players=0))
    assert perms == [(), (), ()]