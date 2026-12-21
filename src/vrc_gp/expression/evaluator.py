"""Numerical evaluation of symbolic expression trees."""

from __future__ import annotations

import numpy as np

from .nodes import ConstantNode, PiNode, VariableNode, OperatorNode, ExpressionNode
from .tree import ExpressionTree


def evaluate_node(node: ExpressionNode, X: np.ndarray) -> np.ndarray:
    """Evaluate one expression node for every row in X."""

    if isinstance(node, ConstantNode):
        return np.full(X.shape[0], node.value, dtype=float)

    if isinstance(node, PiNode):
        return np.full(X.shape[0], np.pi, dtype=float)

    if isinstance(node, PiNode):
        return np.full(X.shape[0], np.pi, dtype=float)

    if isinstance(node, VariableNode):
        if node.index >= X.shape[1]:
            raise ValueError(
                f"Variable X_{node.index} requested, but X has only "
                f"{X.shape[1]} feature(s)."
            )
        return X[:, node.index]

    if isinstance(node, OperatorNode):
        values = [evaluate_node(child, X) for child in node.children]

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if node.operator == "+":
                return values[0] + values[1]
            if node.operator == "-":
                return values[0] - values[1]
            if node.operator == "*":
                return values[0] * values[1]
            if node.operator == "/":
                return values[0] / values[1]
            if node.operator == "square":
                return np.square(values[0])

    raise TypeError(f"Unsupported expression node: {type(node).__name__}")


def evaluate(tree: ExpressionTree, X: np.ndarray) -> np.ndarray:
    """Evaluate an expression tree over a 2D feature matrix."""

    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError(
            f"X must be a 2D array (samples, features); received shape {X.shape}."
        )

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must contain at least one sample and one feature.")

    return np.asarray(evaluate_node(tree.root, X), dtype=float)
