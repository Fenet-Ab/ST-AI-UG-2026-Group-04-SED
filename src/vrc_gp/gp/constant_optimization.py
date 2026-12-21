
"""Numerical constant optimization for symbolic expression trees."""

import numpy as np
from scipy.optimize import minimize

from ..expression import ConstantNode, evaluate


INVALID_OBJECTIVE = 1e12


def optimize_constants(tree, X, y, max_iterations=100):
    """Optimize numerical constants while preserving tree structure.

    Uses the derivative-free Nelder-Mead method.

    Returns:
        A copy of the tree with optimized constants when optimization
        improves the objective. Otherwise, returns the original copy.
    """

    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("X and y must contain matching samples.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must contain finite values.")

    optimized_tree = tree.copy()

    constants = [
        node for node in optimized_tree.traverse()
        if isinstance(node, ConstantNode)
    ]

    if not constants:
        return optimized_tree

    initial_values = np.array(
        [node.value for node in constants],
        dtype=float,
    )

    if not np.all(np.isfinite(initial_values)):
        return optimized_tree

    def objective(values):
        if not np.all(np.isfinite(values)):
            return INVALID_OBJECTIVE

        for node, value in zip(constants, values):
            node.value = float(value)

        try:
            predictions = evaluate(optimized_tree, X)

            if predictions.shape != y.shape:
                return INVALID_OBJECTIVE

            if not np.all(np.isfinite(predictions)):
                return INVALID_OBJECTIVE

            rmse = np.sqrt(np.mean((predictions - y) ** 2))

            return (
                float(rmse)
                if np.isfinite(rmse)
                else INVALID_OBJECTIVE
            )

        except (ValueError, TypeError, FloatingPointError, OverflowError):
            return INVALID_OBJECTIVE

    # Keep the initial solution in case optimization does not improve it.
    initial_error = objective(initial_values)

    result = minimize(
        objective,
        initial_values,
        method="Nelder-Mead",
        options={"maxiter": max_iterations},
    )

    if (
        result.x is not None
        and np.all(np.isfinite(result.x))
        and np.isfinite(result.fun)
        and result.fun < initial_error
    ):
        for node, value in zip(constants, result.x):
            node.value = float(value)
    else:
        for node, value in zip(constants, initial_values):
            node.value = float(value)

    return optimized_tree
