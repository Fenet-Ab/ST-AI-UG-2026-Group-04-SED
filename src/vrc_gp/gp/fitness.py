
"""Fitness evaluation for symbolic expression trees."""

import numpy as np

from ..expression import ExpressionTree, evaluate

INVALID_FITNESS = 1e12


def calculate_rmse(
    tree: ExpressionTree,
    X: np.ndarray,
    y: np.ndarray,
) -> float:
    """Calculate prediction RMSE for an expression tree."""

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("X and y must contain matching samples.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("Training data must contain finite values.")

    try:
        predictions = evaluate(tree, X)

        if predictions.shape != y.shape:
            return INVALID_FITNESS

        if not np.all(np.isfinite(predictions)):
            return INVALID_FITNESS

        rmse = np.sqrt(np.mean((predictions - y) ** 2))

        if not np.isfinite(rmse):
            return INVALID_FITNESS

        return float(rmse)

    except (ValueError, TypeError, FloatingPointError):
        return INVALID_FITNESS


def calculate_fitness(
    tree: ExpressionTree,
    X: np.ndarray,
    y: np.ndarray,
    complexity_weight: float = 0.01,
    rmse: float | None = None,
) -> float:
    """Calculate fitness using normalized RMSE and tree complexity.

    Lower fitness is better.

    Fitness = normalized RMSE + complexity penalty
    """

    if not np.isfinite(complexity_weight) or complexity_weight < 0:
        raise ValueError("complexity_weight must be non-negative and finite.")

    y = np.asarray(y, dtype=float).reshape(-1)

    if not np.all(np.isfinite(y)):
        raise ValueError("Target values must contain finite values.")

    if rmse is None:
        rmse = calculate_rmse(tree, X, y)

    if not np.isfinite(rmse) or rmse >= INVALID_FITNESS:
        return INVALID_FITNESS

    # Normalize prediction error using the target standard deviation.
    target_scale = float(np.std(y))
    normalized_rmse = rmse / max(target_scale, 1e-12)

    # Penalize larger expression trees.
    complexity_penalty = complexity_weight * tree.size()

    return float(normalized_rmse + complexity_penalty)
