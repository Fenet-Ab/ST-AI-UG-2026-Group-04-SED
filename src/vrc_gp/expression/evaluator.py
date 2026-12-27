"""Numerical evaluation of symbolic expression trees."""

from __future__ import annotations

import numpy as np

from .nodes import ConstantNode, PiNode, VariableNode, OperatorNode, ExpressionNode
from .tree import ExpressionTree


SAFE_EPSILON = 1e-8
MAX_EXP_INPUT = 700.0
MIN_EXP_INPUT = -700.0
MAX_SAFE_VALUE = 1e100


def _sanitize(values: np.ndarray) -> np.ndarray:
    """Replace NaN and infinite values with finite bounds."""
    values = np.asarray(values, dtype=float)

    if np.isfinite(values).all():
        return values

    return np.nan_to_num(
        values,
        nan=0.0,
        posinf=MAX_SAFE_VALUE,
        neginf=-MAX_SAFE_VALUE,
    )


def apply_operator(operator: str, values: list[np.ndarray]) -> np.ndarray:
    """Apply one operator to its children's values, keeping outputs finite."""

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if operator == "+":
            return _sanitize(values[0] + values[1])
        if operator == "-":
            return _sanitize(values[0] - values[1])
        if operator == "*":
            return _sanitize(values[0] * values[1])
        if operator == "/":
            safe_denom = np.where(
                np.abs(values[1]) <= SAFE_EPSILON,
                np.where(values[1] < 0, -1.0, 1.0),
                values[1],
            )
            return _sanitize(values[0] / safe_denom)
        if operator == "^":
            return _sanitize(np.power(values[0], values[1]))
        if operator == "square":
            return _sanitize(np.square(values[0]))
        if operator == "sin":
            return _sanitize(np.sin(values[0]))
        if operator == "cos":
            return _sanitize(np.cos(values[0]))
        if operator == "ln":
            return _sanitize(np.log(np.maximum(values[0], SAFE_EPSILON)))
        if operator == "sqrt":
            return _sanitize(np.sqrt(np.maximum(values[0], 0.0)))
        if operator == "exp":
            return _sanitize(
                np.exp(np.clip(values[0], MIN_EXP_INPUT, MAX_EXP_INPUT))
            )

    raise TypeError(f"Unsupported operator: {operator}")


def evaluate_terminal(node: ExpressionNode, X: np.ndarray) -> np.ndarray:
    """Evaluate a constant, pi, or variable node."""

    if isinstance(node, ConstantNode):
        return _sanitize(np.full(X.shape[0], node.value, dtype=float))

    if isinstance(node, PiNode):
        return np.full(X.shape[0], np.pi, dtype=float)

    if isinstance(node, VariableNode):
        if node.index >= X.shape[1]:
            raise ValueError(
                f"Variable X_{node.index} requested, but X has only "
                f"{X.shape[1]} feature(s)."
            )
        return _sanitize(X[:, node.index])

    raise TypeError(f"Unsupported expression node: {type(node).__name__}")


def evaluate_node(node: ExpressionNode, X: np.ndarray) -> np.ndarray:
    """Evaluate one expression node safely so outputs remain finite."""

    if isinstance(node, OperatorNode):
        return apply_operator(
            node.operator,
            [evaluate_node(child, X) for child in node.children],
        )

    return evaluate_terminal(node, X)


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
