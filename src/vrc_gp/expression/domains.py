"""Numerical domain rules shared by validation and repair.

Both modules must agree on when an operator is unsafe, so the rule lives here
once: given the values of an operator's children on the training inputs, return
the name of the violated rule, or None when the operator is safe.
"""

import numpy as np

from .evaluator import MAX_EXP_INPUT


DOMAIN_EPSILON = 1e-8


def domain_violation(operator, child_values, epsilon=DOMAIN_EPSILON):
    """Return the violated domain rule for one operator, or None."""

    if operator == "/":
        if np.any(np.abs(child_values[1]) <= epsilon):
            return "unsafe_division"

    elif operator == "^":
        base, exponent = child_values

        zero_to_negative = np.any((np.abs(base) <= epsilon) & (exponent < 0))
        negative_to_fraction = np.any(
            (base < 0) & (exponent != np.round(exponent))
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            powers = np.power(base, exponent)

        if (
            zero_to_negative
            or negative_to_fraction
            or not np.all(np.isfinite(powers))
        ):
            return "unsafe_power"

    elif operator == "ln":
        if np.any(child_values[0] <= epsilon):
            return "unsafe_ln"

    elif operator == "sqrt":
        if np.any(child_values[0] < 0):
            return "unsafe_sqrt"

    elif operator == "exp":
        if np.any(np.abs(child_values[0]) > MAX_EXP_INPUT):
            return "unsafe_exp"

    return None
