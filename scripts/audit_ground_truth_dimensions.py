
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.expression.nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    DIMENSIONLESS,
)
from src.vrc_gp.expression.tree import ExpressionTree
from src.vrc_gp.expression.units import (
    add_dimensions,
    subtract_dimensions,
    scale_dimension,
    dimensions_equal,
    is_dimensionless,
    DimensionError,
)


AUDIT_ONLY_DIMENSIONLESS_FUNCTIONS = {"exp", "arcsin", "tanh"}


@dataclass
class AuditUnaryNode:
    """Audit-only unary node for ground-truth functions outside GP grammar."""

    operator: str
    child: object


def infer_audit_dimension(node, variable_dimensions):
    """Infer dimensions for ground-truth ASTs, including audit-only ops."""

    if isinstance(node, AuditUnaryNode):
        arg_dim = infer_audit_dimension(node.child, variable_dimensions)
        if not is_dimensionless(arg_dim):
            raise DimensionError(
                f"Function '{node.operator}' requires a dimensionless argument."
            )
        return DIMENSIONLESS

    if isinstance(node, ConstantNode):
        return DIMENSIONLESS

    if isinstance(node, PiNode):
        return DIMENSIONLESS

    if isinstance(node, VariableNode):
        if node.index >= len(variable_dimensions):
            raise DimensionError(
                f"Variable X_{node.index} has no dimension metadata."
            )
        return tuple(variable_dimensions[node.index])

    if isinstance(node, OperatorNode):
        child_dimensions = [
            infer_audit_dimension(child, variable_dimensions)
            for child in node.children
        ]

        op = node.operator

        if op in {"+", "-"}:
            left, right = child_dimensions
            if not dimensions_equal(left, right):
                raise DimensionError(
                    f"Dimensional mismatch at '{op}': {left} versus {right}"
                )
            return left

        if op == "*":
            return add_dimensions(child_dimensions[0], child_dimensions[1])

        if op == "/":
            return subtract_dimensions(
                child_dimensions[0], child_dimensions[1]
            )

        if op == "^":
            base, exponent = child_dimensions
            exponent_node = node.children[1]

            if not is_dimensionless(exponent):
                raise DimensionError("Exponent must be dimensionless.")

            if isinstance(exponent_node, ConstantNode):
                return scale_dimension(base, exponent_node.value)
            if isinstance(exponent_node, PiNode):
                if not is_dimensionless(base):
                    raise DimensionError(
                        "A dimensional base cannot have pi as its exponent."
                    )
                return DIMENSIONLESS
            if not is_dimensionless(base):
                raise DimensionError(
                    "A variable exponent requires a dimensionless base."
                )
            return DIMENSIONLESS

        if op == "square":
            return scale_dimension(child_dimensions[0], 2.0)

        if op == "sqrt":
            return scale_dimension(child_dimensions[0], 0.5)

        if op in {"sin", "cos", "ln"}:
            if not is_dimensionless(child_dimensions[0]):
                raise DimensionError(
                    f"Function '{op}' requires a dimensionless argument."
                )
            return DIMENSIONLESS

        raise DimensionError(f"Unsupported operator: {op}")

    raise DimensionError("Unsupported expression node.")


class GroundTruthParser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def consume(self):
        token = self.peek()
        if token is None:
            raise ValueError("Unexpected end of tokens")
        self.pos += 1
        return token

    def parse(self):
        root = self.expression()

        if self.peek() is not None:
            raise ValueError(
                f"Unexpected token: {self.peek()}"
            )

        return ExpressionTree(root)

    def expression(self):
        node = self.term()

        while self.peek() in {"+", "-"}:
            op = self.consume()
            right = self.term()
            node = OperatorNode(op, [node, right])

        return node

    def term(self):
        node = self.unary()

        while self.peek() in {"*", "/"}:
            op = self.consume()
            right = self.unary()
            node = OperatorNode(op, [node, right])

        return node

    def unary(self):
        if self.peek() == "u-":
            self.consume()

            # Unary minus does not change dimensions.
            return OperatorNode(
                "*",
                [ConstantNode(-1), self.unary()]
            )

        return self.power()

    def power(self):
        node = self.primary()

        # Feynman postfix powers: ^2 and ^3.
        while self.peek() in {"^2", "^3"}:
            op = self.consume()

            if op == "^2":
                node = OperatorNode("square", [node])
            else:
                node = OperatorNode(
                    "^", [node, ConstantNode(3)]
                )

        # Standard infix power: X_0 ^ 3.
        if self.peek() == "^":
            self.consume()
            exponent = self.unary()
            node = OperatorNode("^", [node, exponent])

        return node

    def primary(self):
        token = self.consume()

        if token == "(":
            node = self.expression()

            if self.consume() != ")":
                raise ValueError("Missing closing parenthesis")

            return node

        if token in {"sin", "cos", "ln", "sqrt"} | AUDIT_ONLY_DIMENSIONLESS_FUNCTIONS:
            if self.consume() != "(":
                raise ValueError(
                    f"Expected '(' after {token}"
                )

            argument = self.expression()

            if self.consume() != ")":
                raise ValueError("Missing closing parenthesis")

            if token in AUDIT_ONLY_DIMENSIONLESS_FUNCTIONS:
                return AuditUnaryNode(token, argument)

            return OperatorNode(token, [argument])

        if token == "pi":
            return PiNode()

        if token.startswith("X_"):
            return VariableNode(int(token[2:]))

        try:
            return ConstantNode(float(token))
        except ValueError:
            raise ValueError(f"Unknown token: {token}")


def audit_benchmark(benchmark):
    base = Path("data/evaluation") / benchmark

    with open(base / "ground_truth.json") as f:
        equations = json.load(f)

    with open(base / "variable_dimensions_preview.json") as f:
        metadata = json.load(f)

    passed = []
    failed = []

    for equation_id, entry in equations.items():
        try:
            tokens = entry["ground_truth_tokens"]
            info = metadata[equation_id]

            variable_names = info["input_variables"]
            dimension_map = info["input_dimensions"]

            variable_dimensions = [
                dimension_map[name]
                for name in variable_names
            ]

            if len(variable_dimensions) != entry["number_of_variables"]:
                raise ValueError(
                    "Variable count does not match metadata"
                )

            tree = GroundTruthParser(tokens).parse()

            calculated = infer_audit_dimension(
                tree.root,
                variable_dimensions
            )

            # pyrefly: ignore[parse-error]
            expected = tuple(info["output_dimension"])

            if not dimensions_equal(calculated, expected):
                raise DimensionError(
                    f"Output mismatch: calculated={calculated}, "
                    f"expected={expected}"
                )

            passed.append(equation_id)

        except Exception as error:
            failed.append((equation_id, str(error)))

    print(f"\n========== {benchmark.upper()} ==========")
    print(f"Total equations: {len(equations)}")
    print(f"Passed: {len(passed)}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nFailures:")
        for equation_id, error in failed:
            print(f"{equation_id}: {error}")

    return passed, failed


if __name__ == "__main__":
    feynman = audit_benchmark("feynman")
    nguyen = audit_benchmark("nguyen")

    total = len(feynman[0]) + len(nguyen[0])
    failures = len(feynman[1]) + len(nguyen[1])

    print("\n========== FINAL SUMMARY ==========")
    print(f"Total: 112")
    print(f"Passed: {total}")
    print(f"Failed: {failures}")
