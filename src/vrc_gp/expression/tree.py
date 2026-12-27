"""Expression tree utilities for symbolic equation discovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from .nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    ExpressionNode,
)


@dataclass
class ExpressionTree:
    """A complete mathematical expression represented as a tree."""

    root: ExpressionNode

    def size(self) -> int:
        """Return the total number of nodes."""

        return sum(1 for _ in self.traverse())

    def depth(self) -> int:
        """Return the maximum number of edges from root to a leaf."""

        def calculate(node: ExpressionNode) -> int:
            if isinstance(node, (ConstantNode, PiNode, VariableNode)):
                return 0

            return 1 + max(calculate(child) for child in node.children)

        return calculate(self.root)

    def traverse(self) -> Iterator[ExpressionNode]:
        """Visit every node in preorder."""

        def visit(node: ExpressionNode):
            yield node

            if isinstance(node, OperatorNode):
                for child in node.children:
                    yield from visit(child)

        yield from visit(self.root)

    def copy(self) -> "ExpressionTree":
        """Return an independent copy of this expression tree."""

        def clone(node: ExpressionNode) -> ExpressionNode:
            if isinstance(node, ConstantNode):
                return ConstantNode(node.value)

            if isinstance(node, PiNode):
                return PiNode()

            if isinstance(node, PiNode):
                return PiNode()

            if isinstance(node, VariableNode):
                return VariableNode(node.index)

            return OperatorNode(
                node.operator,
                [clone(child) for child in node.children],
            )

        return ExpressionTree(clone(self.root))

    def to_string(self) -> str:
        """Convert the tree into a readable mathematical expression."""

        def format_node(node: ExpressionNode) -> str:
            if isinstance(node, ConstantNode):
                return str(node.value)

            if isinstance(node, PiNode):
                return "pi"

            if isinstance(node, PiNode):
                return "pi"

            if isinstance(node, VariableNode):
                return f"X_{node.index}"

            if node.operator == "square":
                return f"({format_node(node.children[0])})^2"

            if node.operator in {"sin", "cos", "ln", "sqrt", "exp"}:
                return f"{node.operator}({format_node(node.children[0])})"

            left = format_node(node.children[0])
            right = format_node(node.children[1])

            # A power binds tighter than a sign and associates to the right,
            # so a square or a negative constant as its base needs brackets.
            base = node.children[0]
            if node.operator == "^" and (
                (isinstance(base, OperatorNode) and base.operator == "square")
                or (isinstance(base, ConstantNode) and base.value < 0)
            ):
                left = f"({left})"

            return f"({left} {node.operator} {right})"

        return format_node(self.root)

    def __str__(self) -> str:
        return self.to_string()
