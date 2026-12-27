
"""Fitness evaluation for symbolic expression trees."""

import numpy as np

from ..expression import ExpressionTree, evaluate

INVALID_FITNESS = 1e12


def calculate_rmse(
    tree: ExpressionTree,
    X: np.ndarray,
    y: np.ndarray,
    predictions: np.ndarray | None = None,
) -> float:
    """Calculate prediction RMSE safely for an expression tree.

    predictions may hold the tree's values on X when they are already known.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("X and y must contain matching samples.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("Training data must contain finite values.")

    try:
        if predictions is None:
            predictions = evaluate(tree, X)

        if predictions.shape != y.shape:
            return INVALID_FITNESS

        if not np.all(np.isfinite(predictions)):
            return INVALID_FITNESS

        errors = predictions - y

        if not np.all(np.isfinite(errors)):
            return INVALID_FITNESS

        # Scale errors before squaring to avoid intermediate overflow.
        max_error = float(np.max(np.abs(errors)))

        if max_error == 0.0:
            return 0.0

        scaled_errors = errors / max_error
        scaled_rmse = np.sqrt(np.mean(scaled_errors ** 2))

        rmse = max_error * scaled_rmse

        if not np.isfinite(rmse) or rmse >= INVALID_FITNESS:
            return INVALID_FITNESS

        return float(rmse)

    except (ValueError, TypeError, FloatingPointError, OverflowError):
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
def calculate_mdl_bic(
    tree: ExpressionTree,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float = 1e-12,
    rmse: float | None = None,
) -> float:
    """
    Calculate MDL/BIC fitness for an expression tree.

    L = (n / 2) * ln(MSE + epsilon)
        + ((|T| + m) / 2) * ln(n)

    Lower values indicate better models.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("X and y must contain matching samples.")

    n = len(y)
    m = X.shape[1]

    if n <= 1:
        raise ValueError("MDL/BIC requires at least two training samples.")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite.")

    if rmse is None:
        rmse = calculate_rmse(tree, X, y)

    if not np.isfinite(rmse) or rmse >= INVALID_FITNESS:
        return INVALID_FITNESS

    mse = rmse ** 2

    complexity = tree.size() + m

    score = (
        (n / 2) * np.log(mse + epsilon)
        + (complexity / 2) * np.log(n)
    )

    if not np.isfinite(score):
        return INVALID_FITNESS

    return float(score)
