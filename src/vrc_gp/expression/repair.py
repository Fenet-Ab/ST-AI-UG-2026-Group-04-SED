"""Validity repair for symbolic expression trees."""

import numpy as np

from .nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    DIMENSION_SIZE,
)
from .tree import ExpressionTree
from .evaluator import evaluate_node, MAX_EXP_INPUT
from .units import (
    infer_dimension,
    dimensions_equal,
    is_dimensionless,
    DimensionError,
)


def _validate_variable_dimensions(variable_dimensions, n_variables):
    """Validate and normalize variable dimension vectors."""
    if len(variable_dimensions) != n_variables:
        raise ValueError(
            "variable_dimensions length must match n_variables."
        )

    normalized = []
    for dim in variable_dimensions:
        if len(dim) != DIMENSION_SIZE or not np.all(np.isfinite(dim)):
            raise ValueError(
                f"Each variable dimension must contain "
                f"{DIMENSION_SIZE} finite values."
            )
        normalized.append(tuple(float(v) for v in dim))
    return normalized


def _clone_node(node):
    """Return an independent deep copy of a single AST node subtree."""
    return ExpressionTree(node).copy().root


def _find_subtree_with_dimension(node, target_dim, var_dims):
    """Return a copy of the largest subtree inside node matching target_dim."""
    try:
        node_dim = infer_dimension(node, var_dims)
        if dimensions_equal(node_dim, target_dim):
            return _clone_node(node)
    except DimensionError:
        pass

    if isinstance(node, OperatorNode):
        for child in node.children:
            match = _find_subtree_with_dimension(child, target_dim, var_dims)
            if match is not None:
                return match

    return None


def _find_dimensionless_subtree(node, var_dims, operator=None, X=None, epsilon=1e-8):
    """Return a copy of a dimensionless (and operator-safe) subtree if one exists."""
    def is_safe_for_op(candidate):
        if operator is None:
            return True
        if isinstance(candidate, ConstantNode):
            if not np.isfinite(candidate.value):
                return False
            if operator == "ln" and candidate.value <= epsilon:
                return False
            if operator == "exp" and abs(candidate.value) > MAX_EXP_INPUT:
                return False
        if X is not None:
            try:
                vals = evaluate_node(candidate, X)
                if not np.all(np.isfinite(vals)):
                    return False
                if operator == "ln" and np.any(vals <= epsilon):
                    return False
                if operator == "exp" and np.any(np.abs(vals) > MAX_EXP_INPUT):
                    return False
            except Exception:
                return False
        return True

    try:
        node_dim = infer_dimension(node, var_dims)
        if is_dimensionless(node_dim) and is_safe_for_op(node):
            return _clone_node(node)
    except DimensionError:
        pass

    if isinstance(node, OperatorNode):
        for child in node.children:
            match = _find_dimensionless_subtree(
                child, var_dims, operator=operator, X=X, epsilon=epsilon
            )
            if match is not None:
                return match

    return None


def _find_variable_with_dimension(target_dim, var_dims):
    """Return the first variable index matching target_dim, or None."""
    for idx, dim in enumerate(var_dims):
        if dimensions_equal(dim, target_dim):
            return idx
    return None


def repair_expression(
    tree,
    n_variables,
    X=None,
    max_depth=3,
    epsilon=1e-8,
    variable_dimensions=None,
):
    """Repair invalid constants, variables, dimensions, domains, and depth.

    Returns:
        repaired_tree: A repaired copy of the expression tree.
        repair_log: Descriptions of the repairs performed.
    """

    if n_variables < 1:
        raise ValueError("n_variables must be positive.")

    if max_depth < 0:
        raise ValueError("max_depth cannot be negative.")

    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be a positive finite number.")

    X = None if X is None else np.asarray(X, dtype=float)

    if X is not None:
        if X.ndim != 2 or X.shape[1] != n_variables:
            raise ValueError("X must have the expected number of features.")

    var_dims = (
        None
        if variable_dimensions is None
        else _validate_variable_dimensions(variable_dimensions, n_variables)
    )

    repaired = tree.copy()
    repair_log = []

    def repair_node(node, depth=0):
        # Prevent excessive expression depth: operators at max_depth
        # would place their children at max_depth + 1.
        if depth > max_depth or (
            depth == max_depth and isinstance(node, OperatorNode)
        ):
            repair_log.append(
                f"Replaced subtree exceeding depth {max_depth}."
            )
            return VariableNode(0)

        if isinstance(node, ConstantNode):
            if not np.isfinite(node.value):
                repair_log.append(
                    f"Replaced non-finite constant {node.value} with 1.0."
                )
                return ConstantNode(1.0)

            return ConstantNode(node.value)

        if isinstance(node, PiNode):
            return PiNode()

        if isinstance(node, VariableNode):
            if node.index >= n_variables:
                new_index = node.index % n_variables
                repair_log.append(
                    f"Changed invalid variable X_{node.index} "
                    f"to X_{new_index}."
                )
                return VariableNode(new_index)

            return VariableNode(node.index)

        if isinstance(node, OperatorNode):
            children = [
                repair_node(child, depth + 1)
                for child in node.children
            ]

            # -------------------------------------------------
            # Structure-preserving dimensional repair
            # -------------------------------------------------
            if var_dims is not None:
                if node.operator in {"+", "-"}:
                    left_dim = infer_dimension(children[0], var_dims)
                    right_dim = infer_dimension(children[1], var_dims)

                    if not dimensions_equal(left_dim, right_dim):
                        reused = _find_subtree_with_dimension(
                            children[1], left_dim, var_dims
                        )
                        if reused is not None:
                            children[1] = reused
                        elif isinstance(
                            children[0],
                            (VariableNode, ConstantNode, PiNode),
                        ):
                            children[1] = _clone_node(children[0])
                        else:
                            match_idx = _find_variable_with_dimension(
                                left_dim, var_dims
                            )
                            if match_idx is not None:
                                children[1] = VariableNode(match_idx)
                            else:
                                children[1] = _clone_node(children[0])

                        repair_log.append(
                            f"Repaired dimensional mismatch at "
                            f"'{node.operator}' by replacing incompatible "
                            f"operand."
                        )

                elif node.operator in {"sin", "cos", "ln", "exp"}:
                    arg_dim = infer_dimension(children[0], var_dims)

                    if not is_dimensionless(arg_dim):
                        reused = _find_dimensionless_subtree(
                            children[0],
                            var_dims,
                            operator=node.operator,
                            X=X,
                            epsilon=epsilon,
                        )
                        if reused is not None:
                            children[0] = reused
                        elif node.operator == "ln":
                            children[0] = ConstantNode(1.0)
                        else:
                            children[0] = ConstantNode(0.0)

                        repair_log.append(
                            f"Repaired dimensional mismatch at "
                            f"'{node.operator}' by making argument "
                            f"dimensionless."
                        )

                elif node.operator == "^":
                    base_dim = infer_dimension(children[0], var_dims)
                    exp_dim = infer_dimension(children[1], var_dims)
                    exponent_node = children[1]

                    invalid_dim_power = (
                        not is_dimensionless(exp_dim)
                        or (
                            isinstance(exponent_node, PiNode)
                            and not is_dimensionless(base_dim)
                        )
                        or (
                            not isinstance(exponent_node, ConstantNode)
                            and not is_dimensionless(base_dim)
                        )
                    )

                    if invalid_dim_power:
                        children[1] = ConstantNode(1.0)
                        repair_log.append(
                            "Repaired dimensional mismatch at '^' by "
                            "replacing exponent with a safe constant."
                        )

            # -------------------------------------------------
            # Numerical domain safety repair
            # -------------------------------------------------
            if node.operator == "/":
                denominator = children[1]
                invalid_denominator = False

                if (
                    isinstance(denominator, ConstantNode)
                    and abs(denominator.value) <= epsilon
                ):
                    invalid_denominator = True

                if X is not None:
                    try:
                        values = evaluate_node(denominator, X)

                        if (
                            not np.all(np.isfinite(values))
                            or np.any(np.abs(values) <= epsilon)
                        ):
                            invalid_denominator = True

                    except (ValueError, TypeError, FloatingPointError):
                        invalid_denominator = True

                if invalid_denominator:
                    repair_log.append(
                        "Replaced invalid division denominator with "
                        "a safe constant."
                    )
                    children[1] = ConstantNode(1.0)

            elif node.operator == "^":
                base = children[0]
                exponent = children[1]
                invalid_power = False
                invalid_base = False

                if (
                    isinstance(base, ConstantNode)
                    and isinstance(exponent, ConstantNode)
                ):
                    if abs(base.value) <= epsilon and exponent.value < 0:
                        invalid_power = True
                    elif (
                        base.value < 0
                        and exponent.value != round(exponent.value)
                    ):
                        invalid_power = True
                    else:
                        with np.errstate(
                            divide="ignore",
                            invalid="ignore",
                            over="ignore",
                        ):
                            val = np.power(base.value, exponent.value)
                        if not np.isfinite(val):
                            invalid_power = True

                if X is not None:
                    try:
                        base_values = evaluate_node(base, X)
                        exponent_values = evaluate_node(exponent, X)

                        if not np.all(np.isfinite(base_values)):
                            invalid_power = True
                            invalid_base = True
                        elif not np.all(np.isfinite(exponent_values)):
                            invalid_power = True
                        else:
                            zero_base_negative_exp = np.any(
                                (np.abs(base_values) <= epsilon)
                                & (exponent_values < 0)
                            )
                            negative_base_fractional_exp = np.any(
                                (base_values < 0)
                                & (
                                    exponent_values
                                    != np.round(exponent_values)
                                )
                            )

                            with np.errstate(
                                divide="ignore",
                                invalid="ignore",
                                over="ignore",
                            ):
                                power_values = np.power(
                                    base_values, exponent_values
                                )

                            if (
                                zero_base_negative_exp
                                or negative_base_fractional_exp
                                or not np.all(np.isfinite(power_values))
                            ):
                                invalid_power = True

                    except (
                        ValueError,
                        TypeError,
                        FloatingPointError,
                        OverflowError,
                    ):
                        invalid_power = True

                if invalid_base:
                    repair_log.append(
                        "Replaced invalid power expression with "
                        "a safe constant."
                    )
                    return ConstantNode(1.0)

                if invalid_power:
                    repair_log.append(
                        "Replaced invalid power exponent with "
                        "a safe constant."
                    )
                    children[1] = ConstantNode(1.0)

            elif node.operator == "ln":
                argument = children[0]
                invalid_ln = False

                if isinstance(argument, ConstantNode) and (
                    not np.isfinite(argument.value)
                    or argument.value <= epsilon
                ):
                    invalid_ln = True

                if X is not None:
                    try:
                        arg_values = evaluate_node(argument, X)

                        if (
                            not np.all(np.isfinite(arg_values))
                            or np.any(arg_values <= epsilon)
                        ):
                            invalid_ln = True

                    except (
                        ValueError,
                        TypeError,
                        FloatingPointError,
                        OverflowError,
                    ):
                        invalid_ln = True

                if invalid_ln:
                    repair_log.append(
                        "Replaced invalid ln argument with "
                        "a safe constant."
                    )
                    children[0] = ConstantNode(1.0)

            elif node.operator == "sqrt":
                argument = children[0]
                invalid_sqrt = False

                if isinstance(argument, ConstantNode) and (
                    not np.isfinite(argument.value)
                    or argument.value < 0
                ):
                    invalid_sqrt = True

                if X is not None:
                    try:
                        arg_values = evaluate_node(argument, X)

                        if (
                            not np.all(np.isfinite(arg_values))
                            or np.any(arg_values < 0)
                        ):
                            invalid_sqrt = True

                    except (
                        ValueError,
                        TypeError,
                        FloatingPointError,
                        OverflowError,
                    ):
                        invalid_sqrt = True

                if invalid_sqrt:
                    repair_log.append(
                        "Replaced invalid sqrt argument with "
                        "a safe constant."
                    )
                    children[0] = ConstantNode(1.0)

            elif node.operator in {"sin", "cos"}:
                argument = children[0]
                invalid_trig = False

                if isinstance(argument, ConstantNode) and (
                    not np.isfinite(argument.value)
                ):
                    invalid_trig = True

                if X is not None:
                    try:
                        arg_values = evaluate_node(argument, X)

                        if not np.all(np.isfinite(arg_values)):
                            invalid_trig = True

                    except (
                        ValueError,
                        TypeError,
                        FloatingPointError,
                        OverflowError,
                    ):
                        invalid_trig = True

                if invalid_trig:
                    repair_log.append(
                        f"Replaced invalid {node.operator} argument with "
                        "a safe constant."
                    )
                    children[0] = ConstantNode(0.0)

            elif node.operator == "exp":
                argument = children[0]
                invalid_exp = False

                if isinstance(argument, ConstantNode) and (
                    not np.isfinite(argument.value)
                    or abs(argument.value) > MAX_EXP_INPUT
                ):
                    invalid_exp = True

                if X is not None:
                    try:
                        arg_values = evaluate_node(argument, X)

                        if (
                            not np.all(np.isfinite(arg_values))
                            or np.any(np.abs(arg_values) > MAX_EXP_INPUT)
                        ):
                            invalid_exp = True

                    except (
                        ValueError,
                        TypeError,
                        FloatingPointError,
                        OverflowError,
                    ):
                        invalid_exp = True

                if invalid_exp:
                    repair_log.append(
                        "Replaced invalid exp argument with "
                        "a safe constant."
                    )
                    children[0] = ConstantNode(0.0)

            return OperatorNode(node.operator, children)

        repair_log.append(
            f"Replaced unsupported node {type(node).__name__} with X_0."
        )
        return VariableNode(0)

    repaired_tree = ExpressionTree(repair_node(repaired.root))

    return repaired_tree, repair_log
