import pytest

from benchmarking.arithmetic import (
    ArithmeticDatasetGenerator,
    ArithmeticExample,
    BinaryOpNode,
    NumberNode,
)


class TestArithmeticDatasetGenerator:
    def test_generate_returns_n_examples(self):
        gen = ArithmeticDatasetGenerator(seed=0)
        examples = gen.generate(5)
        assert len(examples) == 5
        assert all(isinstance(e, ArithmeticExample) for e in examples)

    def test_seeded_generation_is_deterministic(self):
        a = ArithmeticDatasetGenerator(seed=42).generate(8)
        b = ArithmeticDatasetGenerator(seed=42).generate(8)
        assert [e.query for e in a] == [e.query for e in b]
        assert [e.answer for e in a] == [e.answer for e in b]

    def test_different_seeds_produce_different_examples(self):
        a = ArithmeticDatasetGenerator(seed=0).generate(8)
        b = ArithmeticDatasetGenerator(seed=1).generate(8)
        assert [e.query for e in a] != [e.query for e in b]

    def test_answer_matches_ast_eval(self):
        for example in ArithmeticDatasetGenerator(seed=0).generate(20):
            assert example.answer == eval(example.query)  # noqa: S307

    def test_query_always_parenthesized(self):
        for example in ArithmeticDatasetGenerator(seed=0).generate(20):
            # Every binary op produces a wrapping pair of parens; for n_ops >= 1
            # the rendered query must start with '(' and end with ')'.
            if example.metadata["n_ops"] >= 1:
                assert example.query.startswith("(")
                assert example.query.endswith(")")

    def test_n_ops_in_range(self):
        gen = ArithmeticDatasetGenerator(n_ops_min=2, n_ops_max=4, seed=0)
        for example in gen.generate(20):
            assert 2 <= example.metadata["n_ops"] <= 4

    def test_operator_count_matches_n_ops(self):
        for example in ArithmeticDatasetGenerator(seed=0).generate(20):
            assert len(example.metadata["operators"]) == example.metadata["n_ops"]

    def test_operand_count_is_n_ops_plus_one(self):
        for example in ArithmeticDatasetGenerator(seed=0).generate(20):
            assert len(example.metadata["operands"]) == example.metadata["n_ops"] + 1

    def test_operands_in_range(self):
        gen = ArithmeticDatasetGenerator(operand_min=2, operand_max=4, seed=0)
        for example in gen.generate(20):
            assert all(2 <= v <= 4 for v in example.metadata["operands"])

    def test_only_supported_operators(self):
        gen = ArithmeticDatasetGenerator(seed=0)
        for example in gen.generate(20):
            assert all(op in gen.OPERATORS for op in example.metadata["operators"])

    def test_metadata_flags(self):
        for example in ArithmeticDatasetGenerator(seed=0).generate(20):
            ops = example.metadata["operators"]
            assert example.metadata["has_mul"] == ("*" in ops)
            assert example.metadata["has_sub"] == ("-" in ops)
            assert example.metadata["expression_style"] == "tree_parenthesized"

    def test_tree_depth_bounds(self):
        for example in ArithmeticDatasetGenerator(n_ops_min=1, n_ops_max=4, seed=0).generate(20):
            n_ops = example.metadata["n_ops"]
            depth = example.metadata["tree_depth"]
            # depth in [ceil(log2(n_ops+1)), n_ops] for binary tree with n_ops internal nodes.
            assert 1 <= depth <= n_ops

    def test_rejects_invalid_n(self):
        with pytest.raises(ValueError):
            ArithmeticDatasetGenerator(seed=0).generate(0)

    def test_rejects_invalid_n_ops_min(self):
        with pytest.raises(ValueError):
            ArithmeticDatasetGenerator(n_ops_min=0)

    def test_rejects_invalid_n_ops_max(self):
        with pytest.raises(ValueError):
            ArithmeticDatasetGenerator(n_ops_min=3, n_ops_max=2)

    def test_rejects_negative_operand_min(self):
        with pytest.raises(ValueError):
            ArithmeticDatasetGenerator(operand_min=-1)

    def test_rejects_invalid_operand_range(self):
        with pytest.raises(ValueError):
            ArithmeticDatasetGenerator(operand_min=5, operand_max=3)


class TestTreeNodes:
    def test_number_node(self):
        node = NumberNode(7)
        assert node.value == 7

    def test_binary_op_node(self):
        node = BinaryOpNode(op="+", left=NumberNode(2), right=NumberNode(3))
        assert node.op == "+"
        assert node.left.value == 2
        assert node.right.value == 3


class TestSingleOpFixed:
    def test_n_ops_zero_not_allowed(self):
        # n_ops_min must be >= 1, so the smallest sample is one binary op.
        gen = ArithmeticDatasetGenerator(n_ops_min=1, n_ops_max=1, seed=0)
        for example in gen.generate(10):
            assert example.metadata["n_ops"] == 1
            assert len(example.metadata["operators"]) == 1
            assert len(example.metadata["operands"]) == 2
            assert example.metadata["tree_depth"] == 1