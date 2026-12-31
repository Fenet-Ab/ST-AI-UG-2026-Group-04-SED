"""Numerical constant optimization for symbolic expression trees."""

import numpy as np
from scipy.optimize import minimize

from ..expression import ConstantNode, OperatorNode, evaluate
from ..expression.units import DimensionError, infer_dimension, is_dimensionless


INVALID_OBJECTIVE = 1e12
LBFGS_MAX_ITERATIONS = 15
SUPPORTED_METHODS = {"nelder-mead", "l-bfgs-b", "levenberg-marquardt"}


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


def eligible_constants(tree, variable_dimensions=None):
    """Return the constants whose value may be tuned continuously.

    Every ConstantNode is eligible except the exponent of a base that carries
    a physical unit: changing that exponent changes the unit of the result.
    """
    frozen = set()

    if variable_dimensions is not None:
        for node in tree.traverse():
            if not isinstance(node, OperatorNode) or node.operator != "^":
                continue
            base, exponent = node.children
            try:
                has_unit = not is_dimensionless(
                    infer_dimension(base, variable_dimensions)
                )
            except DimensionError:
                # The base mixes units already (search without repair), so its
                # exponent cannot make the expression any less consistent.
                has_unit = False
            if has_unit:
                frozen.add(id(exponent))

    return [
        node for node in tree.traverse()
        if isinstance(node, ConstantNode) and id(node) not in frozen
    ]


def _levenberg_marquardt(
    start, residuals, count_evaluation, update_best, stats, max_iterations
):
    """Minimize the sum of squared residuals over the constants.

    A step d solves (J'J + mu diag(J'J)) d = -J'r, where r holds the residuals
    and J their derivatives with respect to the constants. The damping mu
    shrinks after a successful step and grows after a failed one.
    """
    values = np.array(start, dtype=float)
    # The caller has already evaluated and counted the starting point.
    errors = residuals(values)
    if errors is None:
        return
    cost = float(np.mean(errors ** 2))
    damping = 1e-3

    for _ in range(max_iterations):
        stats["gradient_calls"] += 1
        jacobian = np.empty((len(errors), len(values)))
        for i in range(len(values)):
            # Square root of the machine precision, relative to the constant.
            step = 1.5e-8 * max(1.0, abs(values[i]))
            shifted = values.copy()
            shifted[i] += step
            count_evaluation(is_gradient=True)
            moved = residuals(shifted)
            if moved is None:
                return
            jacobian[:, i] = (moved - errors) / step

        with np.errstate(all="ignore"):
            normal = jacobian.T @ jacobian
            slope = jacobian.T @ errors
        if not (np.all(np.isfinite(normal)) and np.all(np.isfinite(slope))):
            return
        # A constant without effect has a zero diagonal entry.
        scale = np.maximum(np.diag(normal), 1e-30)

        improved = False
        for _ in range(4):
            step = np.linalg.lstsq(
                normal + damping * np.diag(scale), -slope, rcond=None
            )[0]
            trial = values + step
            count_evaluation(is_gradient=False)
            trial_errors = residuals(trial)
            if trial_errors is not None:
                trial_cost = float(np.mean(trial_errors ** 2))
                if trial_cost < cost:
                    improved = True
                    break
            damping *= 10.0
        if not improved:
            return

        stats["iterations"] += 1
        gain = (cost - trial_cost) / cost
        values, errors, cost = trial, trial_errors, trial_cost
        update_best(values, float(np.sqrt(cost)))
        damping = max(damping / 10.0, 1e-12)
        if gain < 1e-6 or cost == 0.0:
            return


def optimize_constants(
    tree,
    X,
    y,
    max_iterations=100,
    method="nelder-mead",
    max_evaluations=None,
    return_stats=False,
    variable_dimensions=None,
):
    """Optimize numerical constants while preserving tree structure.

    Supported methods:
        - "nelder-mead" (default): preserves existing derivative-free behavior.
        - "levenberg-marquardt": damped least squares on the residuals. Each
          column of the finite-difference Jacobian costs one evaluation.
        - "l-bfgs-b": quasi-Newton optimization capped at 15 iterations,
          counting both function and finite-difference gradient evaluations
          against max_evaluations when provided. No bounds are imposed on
          the constants.

    variable_dimensions, when given, keeps exponents of dimensional bases
    fixed (see eligible_constants).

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

    constants = eligible_constants(optimized_tree, variable_dimensions)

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

    def residuals(values):
        """Prediction errors for the given constants, None if not finite."""
        if not np.all(np.isfinite(values)):
            return None
        set_values(values)
        with np.errstate(all="ignore"):
            errors = evaluate(optimized_tree, X) - y
        if errors.shape != y.shape or not np.all(np.isfinite(errors)):
            return None
        return errors if np.max(np.abs(errors)) < 1e150 else None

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

    def count_evaluation(is_gradient):
        check_budget()
        if is_gradient:
            stats["gradient_evaluations"] += 1
        else:
            stats["function_evaluations"] += 1
        stats["total_evaluations"] = (
            stats["function_evaluations"] + stats["gradient_evaluations"]
        )

    def counted_eval(values, is_gradient=False):
        count_evaluation(is_gradient)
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

    elif normalized_method == "levenberg-marquardt":
        try:
            _levenberg_marquardt(
                initial_values, residuals, count_evaluation, update_best,
                stats, max_iterations,
            )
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
