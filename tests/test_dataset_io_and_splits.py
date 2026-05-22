import pytest

from benchmarking.arithmetic import ArithmeticDatasetGenerator, ArithmeticExample
from benchmarking.jsonl_io import load_examples, save_examples
from benchmarking.splits import (
    LARGE_SPLITS,
    SMALL_SPLITS,
    SplitSpec,
    build_splits,
    save_splits,
)


class TestJsonlIO:
    def test_round_trip(self, tmp_path):
        gen = ArithmeticDatasetGenerator(seed=0)
        original = gen.generate(5)
        path = tmp_path / "data.jsonl"
        save_examples(original, path)

        loaded = load_examples(path)
        assert len(loaded) == len(original)
        for a, b in zip(original, loaded):
            assert a.query == b.query
            assert a.answer == b.answer
            assert a.metadata == b.metadata

    def test_save_creates_parent_dir(self, tmp_path):
        gen = ArithmeticDatasetGenerator(seed=0)
        out = tmp_path / "nested" / "deep" / "data.jsonl"
        save_examples(gen.generate(2), out)
        assert out.exists()

    def test_skips_blank_lines(self, tmp_path):
        path = tmp_path / "data.jsonl"
        path.write_text(
            '{"query": "(1 + 2)", "answer": 3, "metadata": {}}\n'
            '\n'
            '{"query": "(2 + 2)", "answer": 4, "metadata": {}}\n'
        )
        examples = load_examples(path)
        assert len(examples) == 2

    def test_rejects_missing_keys(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"query": "(1 + 2)"}\n')
        with pytest.raises(ValueError):
            load_examples(path)


class TestBuildSplits:
    def test_small_splits_have_expected_sizes(self):
        splits = build_splits(SMALL_SPLITS, seed=0)
        assert splits["train"][0].metadata["n_ops"] in (1, 2, 3)
        for name, spec in SMALL_SPLITS.items():
            assert len(splits[name]) == spec.size

    def test_splits_respect_n_ops_range(self):
        splits = build_splits(SMALL_SPLITS, seed=0)
        for name, spec in SMALL_SPLITS.items():
            for ex in splits[name]:
                assert spec.n_ops_min <= ex.metadata["n_ops"] <= spec.n_ops_max

    def test_splits_respect_operand_range(self):
        splits = build_splits(SMALL_SPLITS, seed=0)
        for name, spec in SMALL_SPLITS.items():
            for ex in splits[name]:
                for operand in ex.metadata["operands"]:
                    assert spec.operand_min <= operand <= spec.operand_max

    def test_seeded_is_deterministic(self):
        a = build_splits(SMALL_SPLITS, seed=42)
        b = build_splits(SMALL_SPLITS, seed=42)
        for name in SMALL_SPLITS:
            assert [ex.query for ex in a[name]] == [ex.query for ex in b[name]]

    def test_distinct_seeds_per_split(self):
        # Each split index gets seed+idx; train and validation share n_ops/operand ranges
        # but should not produce identical sequences.
        cfg = {
            "a": SplitSpec(size=20, n_ops_min=1, n_ops_max=3, operand_min=1, operand_max=9),
            "b": SplitSpec(size=20, n_ops_min=1, n_ops_max=3, operand_min=1, operand_max=9),
        }
        splits = build_splits(cfg, seed=7)
        queries_a = [ex.query for ex in splits["a"]]
        queries_b = [ex.query for ex in splits["b"]]
        assert queries_a != queries_b

    def test_large_splits_config_sizes(self):
        assert LARGE_SPLITS["train"].size == 10_000
        assert LARGE_SPLITS["validation"].size == 1_000


class TestSaveSplits:
    def test_writes_all_splits(self, tmp_path):
        cfg = {
            "train": SplitSpec(size=5, n_ops_min=1, n_ops_max=2, operand_min=1, operand_max=9),
            "validation": SplitSpec(size=3, n_ops_min=1, n_ops_max=2, operand_min=1, operand_max=9),
        }
        splits = build_splits(cfg, seed=0)
        paths = save_splits(splits, tmp_path)

        assert set(paths.keys()) == {"train", "validation"}
        for name, path in paths.items():
            assert path.exists()
            reloaded = load_examples(path)
            assert len(reloaded) == cfg[name].size