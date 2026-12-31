"""Validation utilities for symbolic expression trees."""

import numpy as np

from .domains import DOMAIN_EPSILON, domain_violation
from .evaluator import apply_operator, evaluate_terminal
from .nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    SUPPORTED_OPERATORS,
    UNARY_OPERATORS,
)
from .units import (
    DimensionError,
    dimensions_equal,
    infer_dimension,
    normalize_dimension,
)


# Error reported when an operator's operand cannot be evaluated at all.
UNEVALUABLE_OPERAND = {
    "/": "invalid_denominator",
    "^": "invalid_power",
    "ln": "invalid_ln_argument",
    "sqrt": "invalid_sqrt_argument",
    "exp": "invalid_exp_argument",
    "sin": "invalid_trig_argument",
    "cos": "invalid_trig_argument",
}


def dimension_problems(
    root, n_variables, variable_dimensions, target_dimension=None
):
    """Return (error_code, message) pairs for unit violations of a tree.

    Two rules are checked: every operator must receive compatible units, and,
    when target_dimension is supplied, the root must carry the target's units.
    """

    if len(variable_dimensions) != n_variables:
        return [(
            "dimensional_error",
            "Number of variable dimension vectors does not match the number "
            "of input variables.",
        )]

    try:
        dimensions = [normalize_dimension(d) for d in variable_dimensions]
        output = infer_dimension(root, dimensions)
    except (DimensionError, ValueError) as exc:
        return [("dimensional_error", str(exc))]

    if target_dimension is not None and not dimensions_equal(
        output, normalize_dimension(target_dimension)
    ):
        return [(
            "wrong_output_dimension",
            f"Expression has dimension {output}, target has "
            f"{tuple(target_dimension)}.",
        )]

    return []


def validate_expression(
    tree,
    X,
    max_depth=3,
    epsilon=DOMAIN_EPSILON,
    variable_dimensions=None,
    target_dimension=None,
):
    """Validate an expression structurally, numerically and dimensionally.

    Unit rules are checked when variable_dimensions is supplied. The output
    unit is checked as well when target_dimension is supplied.

    Returns:
        A dictionary with "is_valid", "errors", "dimension_errors" and
        "predictions" (the tree's values on X, or None if not evaluable).
    """

    if target_dimension is not None and variable_dimensions is None:
        raise ValueError(
            "target_dimension requires variable_dimensions."
        )

    X = np.asarray(X, dtype=float)
    errors = set()
    n_variables = X.shape[1]

    def inspect(node, depth=0):
        """Record the node's errors and return its values (None if unusable)."""

        reportable = depth <= max_depth
        if not reportable:
            errors.add("excessive_depth")

        def report(code):
            if reportable:
                errors.add(code)

        if isinstance(node, OperatorNode):
            if node.operator not in SUPPORTED_OPERATORS:
                report("unsupported_operator")
                return None

            expected = 1 if node.operator in UNARY_OPERATORS else 2
            if len(node.children) != expected:
                report("invalid_operator_structure")
                return None

            values = [inspect(child, depth + 1) for child in node.children]

            if any(value is None for value in values):
                if node.operator in UNEVALUABLE_OPERAND:
                    report(UNEVALUABLE_OPERAND[node.operator])
                return None

            violation = domain_violation(node.operator, values, epsilon)
            if violation is not None:
                report(violation)

            return apply_operator(node.operator, values)

        if isinstance(node, ConstantNode):
            if not np.isfinite(node.value):
                report("non_finite_constant")

        elif isinstance(node, VariableNode):
            if node.index >= n_variables:
                report("invalid_variable")
                return None

        elif not isinstance(node, PiNode):
            report("unsupported_node")
            return None

        return evaluate_terminal(node, X)

    predictions = inspect(tree.root)
    if predictions is None:
        errors.add("evaluation_error")

    problems = (
        []
        if variable_dimensions is None
        else dimension_problems(
            tree.root, n_variables, variable_dimensions, target_dimension
        )
    )
    errors.update(code for code, _ in problems)

    return {
        "is_valid": len(errors) == 0,
        "errors": sorted(errors),
        "dimension_errors": [message for _, message in problems],
        "predictions": predictions,
    }


def is_valid(
    tree,
    X=None,
    variable_dimensions=None,
    max_depth=3,
    epsilon=DOMAIN_EPSILON,
    target_dimension=None,
):
    """Return whether an expression is valid.

    Supply X to check numerical domain safety. Without X, only unit rules can
    be checked.
    """

    if X is None:
        if variable_dimensions is None:
            raise ValueError(
                "Provide X for numerical validation or "
                "variable_dimensions for dimensional validation."
            )

        return not dimension_problems(
            tree.root,
            len(variable_dimensions),
            variable_dimensions,
            target_dimension,
        )

    return validate_expression(
        tree,
        X,
        max_depth=max_depth,
        epsilon=epsilon,
        variable_dimensions=variable_dimensions,
        target_dimension=target_dimension,
    )["is_valid"]
