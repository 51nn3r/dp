import pytest

from benchmarking.arithmetic import ArithmeticExample
from evaluation.metrics import (
    AnswerExtractor,
    Prediction,
    aggregate,
    answer_abs_bucket,
    breakdown,
    breakdown_by_answer_abs,
    breakdown_by_has_mul,
    breakdown_by_has_sub,
    breakdown_by_n_ops,
    breakdown_by_tree_depth,
    make_prediction,
)


def _example(query: str, answer: int | float, **meta) -> ArithmeticExample:
    default_meta = {
        "n_ops": 1,
        "tree_depth": 1,
        "operators": ["+"],
        "operands": [1, 2],
        "has_mul": False,
        "has_sub": False,
        "expression_style": "tree_parenthesized",
    }
    default_meta.update(meta)
    return ArithmeticExample(query=query, answer=answer, metadata=default_meta)


class TestAnswerExtractor:
    def test_returns_last_integer(self):
        assert AnswerExtractor().extract("step 1: 3 + 5 = 8") == 8

    def test_returns_negative(self):
        assert AnswerExtractor().extract("the answer is -7") == -7

    def test_returns_float(self):
        assert AnswerExtractor().extract("result: 3.14") == 3.14

    def test_returns_none_for_no_number(self):
        assert AnswerExtractor().extract("no digits here") is None

    def test_returns_last_when_many(self):
        assert AnswerExtractor().extract("12 then 7 then 99") == 99

    def test_returns_int_when_value_is_integer_float(self):
        assert AnswerExtractor().extract("42.0") == 42
        assert isinstance(AnswerExtractor().extract("42.0"), int)


class TestMakePrediction:
    def test_correct(self):
        ex = _example("(1 + 2)", 3)
        p = make_prediction(ex, "the answer is 3", AnswerExtractor())
        assert p.parsed_answer == 3
        assert p.is_correct is True

    def test_wrong(self):
        ex = _example("(1 + 2)", 3)
        p = make_prediction(ex, "the answer is 4", AnswerExtractor())
        assert p.parsed_answer == 4
        assert p.is_correct is False

    def test_parse_fail(self):
        ex = _example("(1 + 2)", 3)
        p = make_prediction(ex, "no digits", AnswerExtractor())
        assert p.parsed_answer is None
        assert p.is_correct is False


class TestAggregate:
    def test_empty(self):
        m = aggregate([])
        assert m.n == 0
        assert m.exact_accuracy == 0.0
        assert m.parse_fail_rate == 0.0
        assert m.mae is None
        assert m.median_ae is None

    def test_all_correct(self):
        preds = [
            make_prediction(_example("(1 + 2)", 3), "3", AnswerExtractor()),
            make_prediction(_example("(2 + 2)", 4), "4", AnswerExtractor()),
        ]
        m = aggregate(preds)
        assert m.n == 2
        assert m.n_parsed == 2
        assert m.n_correct == 2
        assert m.exact_accuracy == 1.0
        assert m.parse_fail_rate == 0.0
        assert m.mae == 0.0
        assert m.median_ae == 0.0

    def test_mixed(self):
        ext = AnswerExtractor()
        preds = [
            make_prediction(_example("a", 3), "3", ext),     # correct
            make_prediction(_example("b", 4), "6", ext),     # wrong, err=2
            make_prediction(_example("c", 5), "no num", ext),  # parse fail
        ]
        m = aggregate(preds)
        assert m.n == 3
        assert m.n_parsed == 2
        assert m.n_correct == 1
        assert m.exact_accuracy == pytest.approx(1 / 3)
        assert m.parse_fail_rate == pytest.approx(1 / 3)
        assert m.mae == pytest.approx(1.0)  # (0 + 2) / 2

    def test_all_parse_fail(self):
        ext = AnswerExtractor()
        preds = [make_prediction(_example("a", 3), "no num", ext)]
        m = aggregate(preds)
        assert m.n_parsed == 0
        assert m.mae is None
        assert m.median_ae is None


class TestBreakdown:
    def _preds(self):
        ext = AnswerExtractor()
        return [
            make_prediction(_example("a", 3, n_ops=1, tree_depth=1, has_mul=False, has_sub=False), "3", ext),
            make_prediction(_example("b", 7, n_ops=2, tree_depth=2, has_mul=True, has_sub=False), "9", ext),
            make_prediction(_example("c", 50, n_ops=2, tree_depth=2, has_mul=False, has_sub=True), "50", ext),
        ]

    def test_breakdown_groups_by_key(self):
        preds = self._preds()
        groups = breakdown(preds, lambda p: p.example.metadata["n_ops"])
        assert set(groups.keys()) == {1, 2}
        assert groups[1].n == 1
        assert groups[2].n == 2

    def test_breakdown_by_n_ops(self):
        groups = breakdown_by_n_ops(self._preds())
        assert groups[1].exact_accuracy == 1.0
        assert groups[2].exact_accuracy == 0.5

    def test_breakdown_by_tree_depth(self):
        groups = breakdown_by_tree_depth(self._preds())
        assert set(groups.keys()) == {1, 2}

    def test_breakdown_by_has_mul(self):
        groups = breakdown_by_has_mul(self._preds())
        assert set(groups.keys()) == {True, False}
        assert groups[True].n == 1
        assert groups[False].n == 2

    def test_breakdown_by_has_sub(self):
        groups = breakdown_by_has_sub(self._preds())
        assert groups[True].n == 1
        assert groups[False].n == 2

    def test_breakdown_by_answer_abs(self):
        groups = breakdown_by_answer_abs(self._preds())
        # 3, 7 -> "0-9"; 50 -> "10-99"
        assert set(groups.keys()) == {"0-9", "10-99"}
        assert groups["0-9"].n == 2
        assert groups["10-99"].n == 1


class TestAnswerAbsBucket:
    def test_buckets(self):
        assert answer_abs_bucket(0) == "0-9"
        assert answer_abs_bucket(9) == "0-9"
        assert answer_abs_bucket(-9) == "0-9"
        assert answer_abs_bucket(10) == "10-99"
        assert answer_abs_bucket(99) == "10-99"
        assert answer_abs_bucket(100) == "100-999"
        assert answer_abs_bucket(999) == "100-999"
        assert answer_abs_bucket(1000) == "1000+"
        assert answer_abs_bucket(-9999) == "1000+"