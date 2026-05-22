import ast
import math
import operator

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