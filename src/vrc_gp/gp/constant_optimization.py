"""Numerical constant optimization for symbolic expression trees."""

import numpy as np
from scipy.optimize import minimize

from ..expression import ConstantNode, evaluate

INVALID_OBJECTIVE = 1e12
LBFGS_MAX_ITERATIONS = 15
SUPPORTED_METHODS = {"nelder-mead", "l-bfgs-b"}


class _EvaluationBudgetExceeded(Exception):
    """Internal signal raised when the evaluation budget is reached."""


def _empty_stats(method, initial_rmse=None):
    return {
        "method": method,
        "function_evaluations": 0,
        "gradient_evaluations": 0,
        "gradient_calls": 0,
        "total_evaluations": 0,
        "iterations": 0,
        "initial_rmse": initial_rmse,
        "final_rmse": initial_rmse,
        "improved": False,
        "budget_exhausted": False,
    }


def optimize_constants(
    tree,
    X,
    y,
    max_iterations=100,
    method="nelder-mead",
    max_evaluations=None,
    return_stats=False,
):
    """Optimize numerical constants while preserving tree structure.

    Supported methods:
        - "nelder-mead" (default): preserves existing derivative-free behavior.
        - "l-bfgs-b": quasi-Newton optimization capped at 15 iterations,
          counting both function and finite-difference gradient evaluations
          against max_evaluations when provided.

    Note:
        Caller must pass ONLY the training split (X, y). Validation and test
        splits must never be supplied to constant optimization.

    Returns:
        optimized_tree (default), or (optimized_tree, stats) if return_stats=True.
    """

    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    normalized_method = str(method).strip().lower()
    if normalized_method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported optimization method '{method}'. "
            f"Choose from: {', '.join(sorted(SUPPORTED_METHODS))}"
        )

    if max_evaluations is not None:
        if not isinstance(max_evaluations, (int, np.integer)) or max_evaluations < 0:
            raise ValueError("max_evaluations must be a non-negative integer or None.")
        max_evaluations = int(max_evaluations)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("X and y must contain matching samples.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must contain finite values.")

    optimized_tree = tree.copy()
    stats = _empty_stats(normalized_method)

    constants = [
        node for node in optimized_tree.traverse() if isinstance(node, ConstantNode)
    ]

    if not constants:
        return (optimized_tree, stats) if return_stats else optimized_tree

    initial_values = np.array(
        [node.value for node in constants],
        dtype=float,
    )

    if not np.all(np.isfinite(initial_values)):
        return (optimized_tree, stats) if return_stats else optimized_tree

    if max_evaluations == 0:
        stats["budget_exhausted"] = True
        return (optimized_tree, stats) if return_stats else optimized_tree

    def set_values(values):
        for node, value in zip(constants, values):
            node.value = float(value)

    def eval_mse_rmse(values):
        if not np.all(np.isfinite(values)):
            return INVALID_OBJECTIVE, INVALID_OBJECTIVE

        set_values(values)

        try:
            predictions = evaluate(optimized_tree, X)

            if predictions.shape != y.shape:
                return INVALID_OBJECTIVE, INVALID_OBJECTIVE

            if not np.all(np.isfinite(predictions)):
                return INVALID_OBJECTIVE, INVALID_OBJECTIVE

            diff = predictions - y
            if not np.all(np.isfinite(diff)):
                return INVALID_OBJECTIVE, INVALID_OBJECTIVE

            max_err = float(np.max(np.abs(diff)))
            if max_err > 1e150:
                return INVALID_OBJECTIVE, INVALID_OBJECTIVE

            with np.errstate(over="ignore", invalid="ignore"):
                mse = float(np.mean(diff * diff))
            rmse = float(np.sqrt(mse)) if np.isfinite(mse) else INVALID_OBJECTIVE

            if not np.isfinite(mse) or not np.isfinite(rmse):
                return INVALID_OBJECTIVE, INVALID_OBJECTIVE

            return mse, rmse

        except (ValueError, TypeError, FloatingPointError, OverflowError):
            return INVALID_OBJECTIVE, INVALID_OBJECTIVE

    def check_budget():
        if (
            max_evaluations is not None
            and stats["total_evaluations"] >= max_evaluations
        ):
            stats["budget_exhausted"] = True
            raise _EvaluationBudgetExceeded()

    def counted_eval(values, is_gradient=False):
        check_budget()
        if is_gradient:
            stats["gradient_evaluations"] += 1
        else:
            stats["function_evaluations"] += 1
        stats["total_evaluations"] = (
            stats["function_evaluations"] + stats["gradient_evaluations"]
        )
        return eval_mse_rmse(values)

    best_state = {
        "values": initial_values.copy(),
        "rmse": INVALID_OBJECTIVE,
    }

    def update_best(values, rmse):
        if (
            np.all(np.isfinite(values))
            and np.isfinite(rmse)
            and rmse < best_state["rmse"]
        ):
            best_state["values"] = np.array(values, dtype=float, copy=True)
            best_state["rmse"] = float(rmse)

    # Evaluate initial constants once and count it in the budget.
    initial_mse, initial_rmse = counted_eval(initial_values, is_gradient=False)
    stats["initial_rmse"] = float(initial_rmse)
    stats["final_rmse"] = float(initial_rmse)
    update_best(initial_values, initial_rmse)

    if normalized_method == "nelder-mead":

        def nelder_mead_objective(values):
            _, rmse = counted_eval(values, is_gradient=False)
            update_best(values, rmse)
            return rmse

        try:
            result = minimize(
                nelder_mead_objective,
                initial_values,
                method="Nelder-Mead",
                options={"maxiter": max_iterations},
            )
            stats["iterations"] = int(getattr(result, "nit", 0) or 0)
            if (
                result.x is not None
                and np.all(np.isfinite(result.x))
                and np.isfinite(result.fun)
            ):
                update_best(result.x, float(result.fun))
        except _EvaluationBudgetExceeded:
            pass

    else:
        # L-BFGS-B capped at 15 iterations, counting both function and
        # finite-difference gradient evaluations inside the shared budget.
        effective_maxiter = min(int(max_iterations), LBFGS_MAX_ITERATIONS)
        n_params = len(initial_values)
        step_base = 1e-7

        def mse_and_grad(values):
            f0, rmse0 = counted_eval(values, is_gradient=False)
            update_best(values, rmse0)

            stats["gradient_calls"] += 1
            grad = np.zeros(n_params, dtype=float)

            for i in range(n_params):
                step = step_base * max(1.0, abs(float(values[i])))
                perturbed = np.array(values, dtype=float, copy=True)
                perturbed[i] += step

                f_plus, rmse_plus = counted_eval(perturbed, is_gradient=True)
                update_best(perturbed, rmse_plus)

                if np.isfinite(f_plus) and np.isfinite(f0):
                    g = (f_plus - f0) / step
                    grad[i] = float(g) if np.isfinite(g) else 0.0
                else:
                    grad[i] = 0.0

            return float(f0), grad

        try:
            result = minimize(
                mse_and_grad,
                initial_values,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": effective_maxiter},
            )
            stats["iterations"] = min(
                int(getattr(result, "nit", 0) or 0),
                effective_maxiter,
            )
        except _EvaluationBudgetExceeded:
            stats["iterations"] = min(stats["gradient_calls"], effective_maxiter)

    if best_state["rmse"] < initial_rmse:
        set_values(best_state["values"])
        stats["final_rmse"] = float(best_state["rmse"])
        stats["improved"] = True
    else:
        set_values(initial_values)
        stats["final_rmse"] = float(initial_rmse)
        stats["improved"] = False

    return (optimized_tree, stats) if return_stats else optimized_tree


def optimize_constants_lbfgs(
    tree,
    X,
    y,
    max_iterations=LBFGS_MAX_ITERATIONS,
    max_evaluations=None,
    return_stats=False,
):
    """Convenience wrapper running L-BFGS-B capped at 15 iterations."""
    return optimize_constants(
        tree,
        X,
        y,
        max_iterations=min(int(max_iterations), LBFGS_MAX_ITERATIONS),
        method="l-bfgs-b",
        max_evaluations=max_evaluations,
        return_stats=return_stats,
    )
