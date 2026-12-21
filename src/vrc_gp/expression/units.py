
"""Dimensional analysis for symbolic expression trees."""

from __future__ import annotations

from .nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    DIMENSIONLESS,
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


def infer_dimension(node, variable_dimensions):
    """Infer and store the dimension vector for every node."""

    if isinstance(node, ConstantNode):
        dimension = DIMENSIONLESS

    elif isinstance(node, PiNode):
        dimension = DIMENSIONLESS

    elif isinstance(node, VariableNode):
        if node.index >= len(variable_dimensions):
            raise DimensionError(
                f"Variable X_{node.index} has no dimension metadata."
            )

        dimension = tuple(variable_dimensions[node.index])

    elif isinstance(node, OperatorNode):
        child_dimensions = [
            infer_dimension(child, variable_dimensions)
            for child in node.children
        ]

        op = node.operator

        if op in {"+", "-"}:
            left, right = child_dimensions

            if not dimensions_equal(left, right):
                raise DimensionError(
                    f"Dimensional mismatch at '{op}': "
                    f"{left} versus {right}"
                )

            dimension = left

        elif op == "*":
            dimension = add_dimensions(
                child_dimensions[0], child_dimensions[1]
            )

        elif op == "/":
            dimension = subtract_dimensions(
                child_dimensions[0], child_dimensions[1]
            )

        elif op == "^":
            base, exponent = child_dimensions
            exponent_node = node.children[1]

            if not is_dimensionless(exponent):
                raise DimensionError(
                    "Exponent must be dimensionless."
                )

            if isinstance(exponent_node, ConstantNode):
                dimension = scale_dimension(
                    base, exponent_node.value
                )
            elif isinstance(exponent_node, PiNode):
                if not is_dimensionless(base):
                    raise DimensionError(
                        "A dimensional base cannot have pi as its exponent."
                    )
                dimension = DIMENSIONLESS
            else:
                if not is_dimensionless(base):
                    raise DimensionError(
                        "A variable exponent requires a dimensionless base."
                    )
                dimension = DIMENSIONLESS

        elif op == "square":
            dimension = scale_dimension(child_dimensions[0], 2.0)

        elif op == "sqrt":
            dimension = scale_dimension(child_dimensions[0], 0.5)

        elif op in {"sin", "cos", "ln", "exp"}:
            if not is_dimensionless(child_dimensions[0]):
                raise DimensionError(
                    f"Function '{op}' requires a dimensionless argument."
                )

            dimension = DIMENSIONLESS

        else:
            raise DimensionError(f"Unsupported operator: {op}")

    else:
        raise DimensionError("Unsupported expression node.")

    # Store the inferred dimension on the node.
    if not isinstance(node, PiNode):
        node.dimension = tuple(dimension)

    return tuple(dimension)
