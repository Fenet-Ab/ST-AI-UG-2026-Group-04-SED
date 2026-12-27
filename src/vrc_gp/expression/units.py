
"""Dimensional analysis for symbolic expression trees."""

from __future__ import annotations

from math import isfinite

from .nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    DIMENSIONLESS,
    DIMENSION_SIZE,
)


TOLERANCE = 1e-9


class DimensionError(ValueError):
    """Raised when an expression violates dimensional rules."""


def add_dimensions(a, b):
    return tuple(x + y for x, y in zip(a, b))


def subtract_dimensions(a, b):
    return tuple(x - y for x, y in zip(a, b))


def scale_dimension(a, factor):
    return tuple(x * factor for x in a)


def dimensions_equal(a, b):
    return (
        len(a) == len(b)
        and all(abs(x - y) < TOLERANCE for x, y in zip(a, b))
    )


def is_dimensionless(dimension):
    return dimensions_equal(dimension, DIMENSIONLESS)


def is_half_integer(value):
    """Return whether value is a multiple of 1/2."""
    return abs(2.0 * value - round(2.0 * value)) < TOLERANCE


def operator_dimension(operator, children, child_dimensions):
    """Return an operator's output dimension from its children's dimensions.

    Raises DimensionError when the operands break the operator's unit rule.
    """

    if operator in {"+", "-"}:
        left, right = child_dimensions
        if not dimensions_equal(left, right):
            raise DimensionError(
                f"Dimensional mismatch at '{operator}': {left} versus {right}"
            )
        return left

    if operator == "*":
        return add_dimensions(*child_dimensions)

    if operator == "/":
        return subtract_dimensions(*child_dimensions)

    if operator == "^":
        base, exponent = child_dimensions
        exponent_node = children[1]

        if not is_dimensionless(exponent):
            raise DimensionError("Exponent must be dimensionless.")

        if is_dimensionless(base):
            return DIMENSIONLESS

        if not isinstance(exponent_node, ConstantNode):
            raise DimensionError(
                "A dimensional base requires a constant exponent."
            )

        # SI exponents are rational; m^-1.667 is not a physical unit.
        if not is_half_integer(exponent_node.value):
            raise DimensionError(
                "A dimensional base requires an integer or half-integer "
                "exponent."
            )

        # A fitted exponent may differ from its half-integer by rounding error;
        # the unit uses the half-integer, so the error cannot accumulate.
        return scale_dimension(base, round(2.0 * exponent_node.value) / 2.0)

    if operator == "square":
        return scale_dimension(child_dimensions[0], 2.0)

    if operator == "sqrt":
        return scale_dimension(child_dimensions[0], 0.5)

    if operator in {"sin", "cos", "ln", "exp"}:
        if not is_dimensionless(child_dimensions[0]):
            raise DimensionError(
                f"Function '{operator}' requires a dimensionless argument."
            )
        return DIMENSIONLESS

    raise DimensionError(f"Unsupported operator: {operator}")


def terminal_dimension(node, variable_dimensions):
    """Return the dimension of a constant, pi, or variable node."""

    if isinstance(node, (ConstantNode, PiNode)):
        return DIMENSIONLESS

    if isinstance(node, VariableNode):
        if node.index >= len(variable_dimensions):
            raise DimensionError(
                f"Variable X_{node.index} has no dimension metadata."
            )
        return tuple(variable_dimensions[node.index])

    raise DimensionError("Unsupported expression node.")


def infer_dimension(node, variable_dimensions):
    """Infer and store the dimension vector for every node."""

    if isinstance(node, OperatorNode):
        dimension = operator_dimension(
            node.operator,
            node.children,
            [
                infer_dimension(child, variable_dimensions)
                for child in node.children
            ],
        )
    else:
        dimension = terminal_dimension(node, variable_dimensions)

    # Store the inferred dimension on the node (PiNode is immutable).
    if not isinstance(node, PiNode):
        node.dimension = tuple(dimension)

    return tuple(dimension)


def normalize_dimension(dimension):
    """Return a dimension as a validated tuple of seven finite floats."""
    values = tuple(float(v) for v in dimension)
    if len(values) != DIMENSION_SIZE or not all(isfinite(v) for v in values):
        raise ValueError(
            f"A dimension must contain {DIMENSION_SIZE} finite values."
        )
    return values
