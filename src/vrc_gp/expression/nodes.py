
"""Node definitions for symbolic mathematical expressions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union


DIMENSION_SIZE = 7
DIMENSIONLESS = (0.0,) * DIMENSION_SIZE

BINARY_OPERATORS = {"+", "-", "*", "/", "^"}
UNARY_OPERATORS = {"square", "sin", "cos", "ln", "sqrt", "exp"}
SUPPORTED_OPERATORS = BINARY_OPERATORS | UNARY_OPERATORS


@dataclass
class ConstantNode:
    """A fixed numerical or optimizable dimensionless constant."""

    value: float
    dimension: tuple[float, ...] = field(
        default=DIMENSIONLESS, compare=False
    )

    def __post_init__(self):
        self.value = float(self.value)


@dataclass(frozen=True)
class PiNode:
    """The fixed mathematical constant pi."""

    dimension: tuple[float, ...] = field(
        default=DIMENSIONLESS, compare=False
    )


@dataclass
class VariableNode:
    """A reference to an input variable, such as X_0 or X_1."""

    index: int
    dimension: tuple[float, ...] | None = field(
        default=None, compare=False
    )

    def __post_init__(self):
        if not isinstance(self.index, int) or self.index < 0:
            raise ValueError("Variable index must be a non-negative integer.")


@dataclass
class OperatorNode:
    """A mathematical operator with child expression nodes."""

    operator: str
    children: list["ExpressionNode"]
    dimension: tuple[float, ...] | None = field(
        default=None, compare=False
    )

    def __post_init__(self):
        if self.operator not in SUPPORTED_OPERATORS:
            raise ValueError(f"Unsupported operator: {self.operator}")

        expected = 1 if self.operator in UNARY_OPERATORS else 2

        if len(self.children) != expected:
            raise ValueError(
                f"Operator '{self.operator}' requires {expected} children."
            )


ExpressionNode = Union[
    ConstantNode, PiNode, VariableNode, OperatorNode
]
