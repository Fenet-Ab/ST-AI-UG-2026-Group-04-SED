"""Parse infix expressions from any compared tool into an ExpressionTree.

Tools report different sizes for the same formula (Operon, for example, folds
a coefficient into each variable node). Parsing every result into one tree
type gives a node count and a unit check that are comparable across methods.

Accepted spellings: X_0, X0, x0 and x_0 for variables; ^ or ** for powers;
log or ln; pi, and E for Euler's number; and gplearn's prefix functions add,
sub, mul, div. Squaring counts as one operator however it is written.
"""

import ast
import math
import re

from .nodes import (
    UNARY_OPERATORS,
    ConstantNode,
    OperatorNode,
    PiNode,
    VariableNode,
)
from .tree import ExpressionTree


VARIABLE_PATTERN = re.compile(r"[xX]_?(\d+)")

INFIX = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Pow: "^",
}

FUNCTION_NAMES = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "pow": "^",
    "log": "ln",
    **{name: name for name in UNARY_OPERATORS},
}


def _operator(operator, children):
    """Build an operator node; x^2 and square(x) become the same node."""
    if (
        operator == "^"
        and isinstance(children[1], ConstantNode)
        and children[1].value == 2.0
    ):
        return OperatorNode("square", children[:1])
    return OperatorNode(operator, children)


def _convert(node):
    if isinstance(node, ast.Expression):
        return _convert(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return ConstantNode(node.value)

    if isinstance(node, ast.Name):
        if node.id == "pi":
            return PiNode()
        if node.id == "E":
            return ConstantNode(math.e)
        match = VARIABLE_PATTERN.fullmatch(node.id)
        if match:
            return VariableNode(int(match.group(1)))
        raise ValueError(f"Unknown name in expression: {node.id}")

    if isinstance(node, ast.UnaryOp):
        operand = _convert(node.operand)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            if isinstance(operand, ConstantNode):
                return ConstantNode(-operand.value)
            return OperatorNode("*", [ConstantNode(-1.0), operand])

    if isinstance(node, ast.BinOp) and type(node.op) in INFIX:
        return _operator(
            INFIX[type(node.op)],
            [_convert(node.left), _convert(node.right)],
        )

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        operator = FUNCTION_NAMES.get(node.func.id)
        arguments = [_convert(argument) for argument in node.args]
        if operator is not None:
            return _operator(operator, arguments)
        raise ValueError(f"Unknown function in expression: {node.func.id}")

    raise ValueError(f"Unsupported syntax: {ast.dump(node)[:80]}")


def parse_expression(text):
    """Return the ExpressionTree for an infix expression string."""
    source = str(text).strip().replace("^", "**")
    try:
        return ExpressionTree(_convert(ast.parse(source, mode="eval")))
    except SyntaxError as exc:
        raise ValueError(f"Cannot parse expression: {text!r}") from exc
