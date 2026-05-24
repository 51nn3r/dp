import ast
import math
import operator
import re
import string
from collections import Counter
from collections.abc import Iterable, Mapping

from dreamer.traces import EpisodeTrace


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class Scorer:
    def score_trace(self, trace: EpisodeTrace) -> float:
        ...


class ArithmeticScorer(Scorer):
    def score_trace(self, trace: EpisodeTrace) -> float:
        if trace.final_answer is None:
            return 0.0

        return self.score_answer(trace.query, trace.final_answer)

    def score_answer(self, query: str, answer: str) -> float:
        try:
            expected = self._evaluate(query)
        except (SyntaxError, ValueError, ZeroDivisionError):
            return 0.0

        try:
            got = float(answer.strip())
        except (ValueError, AttributeError):
            return 0.0

        if math.isnan(got) or math.isnan(expected):
            return 0.0

        return 1.0 if math.isclose(got, expected, rel_tol=1e-6, abs_tol=1e-9) else 0.0

    def _evaluate(self, expression: str) -> float:
        tree = ast.parse(expression.strip(), mode="eval")

        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)

        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported binary operator: {type(node.op).__name__}")

            return op(self._eval_node(node.left), self._eval_node(node.right))

        if isinstance(node, ast.UnaryOp):
            op = _UNARY_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported unary operator: {type(node.op).__name__}")

            return op(self._eval_node(node.operand))

        raise ValueError(f"unsupported node: {type(node).__name__}")


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", flags=re.UNICODE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS_RE = re.compile(r"\s+")


def _normalize_text(s: str) -> str:
    # HotpotQA-style: lowercase, strip articles + punctuation, collapse whitespace
    s = s.lower()
    s = _ARTICLES_RE.sub(" ", s)
    s = s.translate(_PUNCT_TABLE)
    s = _WS_RE.sub(" ", s).strip()

    return s


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_text(pred).split()
    g_toks = _normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0

    if not p_toks or not g_toks:
        return 0.0

    common = Counter(p_toks) & Counter(g_toks)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0

    precision = n_common / len(p_toks)
    recall = n_common / len(g_toks)

    return 2 * precision * recall / (precision + recall)


class QAF1Scorer(Scorer):
    """Token F1 over a query→gold lookup, with EM short-circuit.

    `golds_by_query` maps the question string to a list of accepted answers
    (best_answer first, then aliases). `score_trace` returns max F1 across all
    aliases, with EM bumping straight to 1.0. Unknown queries score 0.0 — this
    keeps rollouts on unseen questions from spuriously rewarding the agent.
    """

    def __init__(self, golds_by_query: Mapping[str, Iterable[str]]):
        self._golds: dict[str, tuple[str, ...]] = {
            q: tuple(a for a in answers if a and a.strip())
            for q, answers in golds_by_query.items()
        }

    def score_trace(self, trace: EpisodeTrace) -> float:
        if trace.final_answer is None:
            return 0.0

        golds = self._golds.get(trace.query)
        if not golds:
            return 0.0

        pred_norm = _normalize_text(trace.final_answer)
        if any(_normalize_text(g) == pred_norm for g in golds):
            return 1.0

        return max(_token_f1(trace.final_answer, g) for g in golds)