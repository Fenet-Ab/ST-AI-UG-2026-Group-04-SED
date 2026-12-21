
"""Validation utilities for symbolic expression trees."""

import numpy as np

from .nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    SUPPORTED_OPERATORS,
    BINARY_OPERATORS,
    UNARY_OPERATORS,
)
from .units import infer_dimension, DimensionError


def validate_expression(
    tree,
    X,
    max_depth=3,
    epsilon=1e-8,
    variable_dimensions=None,
):
    """
    Validate an expression numerically and dimensionally.

    If variable_dimensions is supplied, dimensional consistency
    is checked in addition to numerical safety.

    Returns:
        A dictionary containing validity status and detected problems.
    """

    errors = []
    dimension_errors = []
    n_variables = X.shape[1]

    def inspect(node, depth=0):
        if depth > max_depth:
            errors.append("excessive_depth")
            return

        if isinstance(node, ConstantNode):
            if not np.isfinite(node.value):
                errors.append("non_finite_constant")

        elif isinstance(node, PiNode):
            pass

        elif isinstance(node, VariableNode):
            if node.index >= n_variables:
                errors.append("invalid_variable")

        elif isinstance(node, OperatorNode):
            if node.operator not in SUPPORTED_OPERATORS:
                errors.append("unsupported_operator")
                return

            expected = (
                1 if node.operator in UNARY_OPERATORS else 2
            )

            if len(node.children) != expected:
                errors.append("invalid_operator_structure")
                return

            if node.operator == "/":
                denominator = node.children[1]

                try:
                    from .tree import ExpressionTree
                    from .evaluator import evaluate

                    denominator_values = evaluate(
                        ExpressionTree(denominator), X
                    )

                    if (
                        not np.all(np.isfinite(denominator_values))
                        or np.any(np.abs(denominator_values) <= epsilon)
                    ):
                        errors.append("unsafe_division")

                except Exception:
                    errors.append("invalid_denominator")

            elif node.operator == "^":
                base = node.children[0]
                exponent = node.children[1]

                try:
                    from .tree import ExpressionTree
                    from .evaluator import evaluate

                    base_values = evaluate(ExpressionTree(base), X)
                    exponent_values = evaluate(ExpressionTree(exponent), X)

                    if (
                        not np.all(np.isfinite(base_values))
                        or not np.all(np.isfinite(exponent_values))
                    ):
                        errors.append("unsafe_power")
                    else:
                        zero_base_negative_exp = np.any(
                            (np.abs(base_values) <= epsilon)
                            & (exponent_values < 0)
                        )
                        negative_base_fractional_exp = np.any(
                            (base_values < 0)
                            & (exponent_values != np.round(exponent_values))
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
                            errors.append("unsafe_power")

                except Exception:
                    errors.append("invalid_power")

            elif node.operator == "ln":
                argument = node.children[0]

                try:
                    from .tree import ExpressionTree
                    from .evaluator import evaluate

                    arg_values = evaluate(ExpressionTree(argument), X)

                    if (
                        not np.all(np.isfinite(arg_values))
                        or np.any(arg_values <= epsilon)
                    ):
                        errors.append("unsafe_ln")

                except Exception:
                    errors.append("invalid_ln_argument")

            elif node.operator == "sqrt":
                argument = node.children[0]

                try:
                    from .tree import ExpressionTree
                    from .evaluator import evaluate

                    arg_values = evaluate(ExpressionTree(argument), X)

                    if (
                        not np.all(np.isfinite(arg_values))
                        or np.any(arg_values < 0)
                    ):
                        errors.append("unsafe_sqrt")

                except Exception:
                    errors.append("invalid_sqrt_argument")

            elif node.operator == "exp":
                argument = node.children[0]

                try:
                    from .tree import ExpressionTree
                    from .evaluator import evaluate, MAX_EXP_INPUT

                    arg_values = evaluate(ExpressionTree(argument), X)

                    if (
                        not np.all(np.isfinite(arg_values))
                        or np.any(np.abs(arg_values) > MAX_EXP_INPUT)
                    ):
                        errors.append("unsafe_exp")

                except Exception:
                    errors.append("invalid_exp_argument")

            elif node.operator in {"sin", "cos"}:
                argument = node.children[0]

                try:
                    from .tree import ExpressionTree
                    from .evaluator import evaluate

                    arg_values = evaluate(ExpressionTree(argument), X)

                    if not np.all(np.isfinite(arg_values)):
                        errors.append("unsafe_trig")

                except Exception:
                    errors.append("invalid_trig_argument")

            for child in node.children:
                inspect(child, depth + 1)

        else:
            errors.append("unsupported_node")

    try:
        inspect(tree.root)

        from .evaluator import evaluate

        predictions = evaluate(tree, X)

        if not np.all(np.isfinite(predictions)):
            errors.append("non_finite_prediction")

    except Exception:
        errors.append("evaluation_error")

    # Dimensional validation is optional for backward compatibility.
    if variable_dimensions is not None:
        try:
            if len(variable_dimensions) != n_variables:
                raise DimensionError(
                    "Number of variable dimension vectors does not "
                    "match the number of input variables."
                )

            for dimension in variable_dimensions:
                if len(dimension) != 7 or not np.all(
                    np.isfinite(dimension)
                ):
                    raise DimensionError(
                        "Each variable dimension must contain "
                        "seven finite values."
                    )

            infer_dimension(tree.root, variable_dimensions)

        except DimensionError as exc:
            dimension_errors.append(str(exc))
            errors.append("dimensional_error")

    errors = sorted(set(errors))

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "dimension_errors": dimension_errors,
    }


def is_valid(
    tree,
    X=None,
    variable_dimensions=None,
    max_depth=3,
    epsilon=1e-8,
):
    """
    Return whether an expression is valid.

    Supply X to check numerical domain safety.
    Without X, only structural and dimensional checks are possible.
    """

    if X is None:
        if variable_dimensions is None:
            raise ValueError(
                "Provide X for numerical validation or "
                "variable_dimensions for dimensional validation."
            )

        try:
            infer_dimension(tree.root, variable_dimensions)
            return True
        except DimensionError:
            return False

    return validate_expression(
        tree,
        X,
        max_depth=max_depth,
        epsilon=epsilon,
        variable_dimensions=variable_dimensions,
    )["is_valid"]
