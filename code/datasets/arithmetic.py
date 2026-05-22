import ast
import operator
import random
from dataclasses import dataclass, field


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}

_TREE_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
}


@dataclass(frozen=True, slots=True)
class NumberNode:
    value: int


@dataclass(frozen=True, slots=True)
class BinaryOpNode:
    op: str
    left: "ExprNode"
    right: "ExprNode"


ExprNode = NumberNode | BinaryOpNode


@dataclass(frozen=True, slots=True, kw_only=True)
class ArithmeticExample:
    query: str
    answer: int | float
    metadata: dict = field(default_factory=dict)


class ArithmeticDatasetGenerator:
    OPERATORS: tuple[str, ...] = ("+", "-", "*")

    def __init__(
        self,
        n_ops_min: int = 1,
        n_ops_max: int = 3,
        operand_min: int = 1,
        operand_max: int = 9,
        seed: int | None = None,
    ):
        if n_ops_min < 1:
            raise ValueError(f"n_ops_min must be >= 1, got {n_ops_min}")
        if n_ops_max < n_ops_min:
            raise ValueError(
                f"n_ops_max must be >= n_ops_min ({n_ops_min}), got {n_ops_max}"
            )
        if operand_min < 0:
            raise ValueError(f"operand_min must be >= 0, got {operand_min}")
        if operand_max < operand_min:
            raise ValueError(
                f"operand_max must be >= operand_min ({operand_min}), got {operand_max}"
            )

        self.n_ops_min = n_ops_min
        self.n_ops_max = n_ops_max
        self.operand_min = operand_min
        self.operand_max = operand_max
        self._rng = random.Random(seed)

    def generate(self, n: int) -> list[ArithmeticExample]:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        return [self._sample() for _ in range(n)]

    def _sample(self) -> ArithmeticExample:
        n_ops = self._rng.randint(self.n_ops_min, self.n_ops_max)
        tree = self._generate_tree(n_ops)
        query = self._render(tree)
        answer = self._eval_tree(tree)

        # Safety: the rendered string must evaluate to the same answer via Python AST.
        ast_answer = self._evaluate(query)
        if ast_answer != answer:
            raise RuntimeError(
                f"tree/string evaluation mismatch: tree={answer}, ast={ast_answer}, "
                f"query={query!r}"
            )

        operators = self._collect_operators(tree)
        operands = self._collect_operands(tree)

        return ArithmeticExample(
            query=query,
            answer=answer,
            metadata={
                "n_ops": n_ops,
                "tree_depth": self._tree_depth(tree),
                "operators": operators,
                "operands": operands,
                "has_mul": "*" in operators,
                "has_sub": "-" in operators,
                "expression_style": "tree_parenthesized",
            },
        )

    def _generate_tree(self, n_ops: int) -> ExprNode:
        if n_ops == 0:
            return NumberNode(self._rng.randint(self.operand_min, self.operand_max))

        left_ops = self._rng.randint(0, n_ops - 1)
        right_ops = n_ops - 1 - left_ops
        left = self._generate_tree(left_ops)
        right = self._generate_tree(right_ops)
        op = self._rng.choice(self.OPERATORS)

        return BinaryOpNode(op=op, left=left, right=right)

    @staticmethod
    def _render(node: ExprNode) -> str:
        if isinstance(node, NumberNode):
            return str(node.value)

        left = ArithmeticDatasetGenerator._render(node.left)
        right = ArithmeticDatasetGenerator._render(node.right)

        return f"({left} {node.op} {right})"

    @staticmethod
    def _eval_tree(node: ExprNode) -> int | float:
        if isinstance(node, NumberNode):
            return node.value

        op = _TREE_OPS[node.op]

        return op(
            ArithmeticDatasetGenerator._eval_tree(node.left),
            ArithmeticDatasetGenerator._eval_tree(node.right),
        )

    @staticmethod
    def _tree_depth(node: ExprNode) -> int:
        if isinstance(node, NumberNode):
            return 0

        return 1 + max(
            ArithmeticDatasetGenerator._tree_depth(node.left),
            ArithmeticDatasetGenerator._tree_depth(node.right),
        )

    @staticmethod
    def _collect_operators(node: ExprNode) -> list[str]:
        if isinstance(node, NumberNode):
            return []

        return (
            [node.op]
            + ArithmeticDatasetGenerator._collect_operators(node.left)
            + ArithmeticDatasetGenerator._collect_operators(node.right)
        )

    @staticmethod
    def _collect_operands(node: ExprNode) -> list[int]:
        if isinstance(node, NumberNode):
            return [node.value]

        return (
            ArithmeticDatasetGenerator._collect_operands(node.left)
            + ArithmeticDatasetGenerator._collect_operands(node.right)
        )

    def _evaluate(self, expression: str) -> int | float:
        tree = ast.parse(expression, mode="eval")

        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval_node(node.operand)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self._eval_node(node.operand)

        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported binary operator: {type(node.op).__name__}")

            return op(self._eval_node(node.left), self._eval_node(node.right))

        raise ValueError(f"unsupported node: {type(node).__name__}")