import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field

from benchmarking.arithmetic import ArithmeticExample


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


class AnswerExtractor:
    def extract(self, text: str) -> int | float | None:
        matches = _NUMBER_RE.findall(text)
        if not matches:
            return None

        try:
            value = float(matches[-1])
        except ValueError:
            return None

        if value.is_integer():
            return int(value)

        return value


@dataclass(frozen=True, slots=True, kw_only=True)
class Prediction:
    example: ArithmeticExample
    raw_output: str
    parsed_answer: int | float | None
    is_correct: bool
    metadata: dict = field(default_factory=dict)


def make_prediction(
    example: ArithmeticExample,
    raw_output: str,
    extractor: AnswerExtractor,
) -> Prediction:
    parsed = extractor.extract(raw_output)
    is_correct = parsed is not None and parsed == example.answer

    return Prediction(
        example=example,
        raw_output=raw_output,
        parsed_answer=parsed,
        is_correct=is_correct,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationMetrics:
    n: int
    n_parsed: int
    n_correct: int
    exact_accuracy: float
    parse_fail_rate: float
    mae: float | None
    median_ae: float | None


def aggregate(predictions: list[Prediction]) -> EvaluationMetrics:
    n = len(predictions)
    if n == 0:
        return EvaluationMetrics(
            n=0, n_parsed=0, n_correct=0,
            exact_accuracy=0.0, parse_fail_rate=0.0,
            mae=None, median_ae=None,
        )

    parsed = [p for p in predictions if p.parsed_answer is not None]
    n_correct = sum(1 for p in parsed if p.is_correct)

    if parsed:
        abs_errors = [abs(p.parsed_answer - p.example.answer) for p in parsed]
        mae = float(sum(abs_errors) / len(abs_errors))
        median_ae = float(statistics.median(abs_errors))
    else:
        mae = None
        median_ae = None

    return EvaluationMetrics(
        n=n,
        n_parsed=len(parsed),
        n_correct=n_correct,
        exact_accuracy=n_correct / n,
        parse_fail_rate=(n - len(parsed)) / n,
        mae=mae,
        median_ae=median_ae,
    )


def breakdown(
    predictions: list[Prediction],
    key_fn: Callable[[Prediction], object],
) -> dict[object, EvaluationMetrics]:
    groups: dict[object, list[Prediction]] = {}
    for p in predictions:
        key = key_fn(p)
        groups.setdefault(key, []).append(p)

    return {k: aggregate(v) for k, v in groups.items()}


_ANSWER_ABS_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 9),
    (10, 99),
    (100, 999),
)


def answer_abs_bucket(value: int | float) -> str:
    abs_value = abs(value)
    for lo, hi in _ANSWER_ABS_BUCKETS:
        if abs_value <= hi:
            return f"{lo}-{hi}"

    return "1000+"


def breakdown_by_n_ops(predictions: list[Prediction]) -> dict[int, EvaluationMetrics]:
    return breakdown(predictions, lambda p: p.example.metadata["n_ops"])


def breakdown_by_tree_depth(predictions: list[Prediction]) -> dict[int, EvaluationMetrics]:
    return breakdown(predictions, lambda p: p.example.metadata["tree_depth"])


def breakdown_by_has_mul(predictions: list[Prediction]) -> dict[bool, EvaluationMetrics]:
    return breakdown(predictions, lambda p: p.example.metadata["has_mul"])


def breakdown_by_has_sub(predictions: list[Prediction]) -> dict[bool, EvaluationMetrics]:
    return breakdown(predictions, lambda p: p.example.metadata["has_sub"])


def breakdown_by_answer_abs(predictions: list[Prediction]) -> dict[str, EvaluationMetrics]:
    return breakdown(predictions, lambda p: answer_abs_bucket(p.example.answer))