"""Validity repair for symbolic expression trees.

Repair runs bottom-up, so every operator sees children that are already valid.
At each operator, unit violations are fixed first and numerical domain
violations second. Unit repair prefers, in order:

1. converting the offending operand with a product of input variables
   (see unit_bridge), which keeps the operand;
2. reusing a compatible subtree of the operand;
3. substituting a safe terminal.

When the target's unit is known, the root is finally converted to it.
"""

import random

import numpy as np

from .domains import DOMAIN_EPSILON, domain_violation
from .evaluator import evaluate_node
from .nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    DIMENSIONLESS,
)
from .tree import ExpressionTree
from .unit_bridge import UnitBridge, build_product
from .units import (
    DimensionError,
    dimensions_equal,
    infer_dimension,
    is_dimensionless,
    normalize_dimension,
    operator_dimension,
)


# operator: (child to replace, safe value, log message)
DOMAIN_FIXES = {
    "/": (1, 1.0, "Replaced invalid division denominator with a safe constant."),
    "^": (1, 1.0, "Replaced invalid power exponent with a safe constant."),
    "ln": (0, 1.0, "Replaced invalid ln argument with a safe constant."),
    "sqrt": (0, 1.0, "Replaced invalid sqrt argument with a safe constant."),
    "exp": (0, 0.0, "Replaced invalid exp argument with a safe constant."),
}

# Largest exponent allowed when snapping the power of a dimensional base.
MAX_SNAPPED_EXPONENT = 4.0


def _clone(node):
    return ExpressionTree(node).copy().root


def _height(node):
    return ExpressionTree(node).depth()


def _subtrees_by_size(node):
    """Return the node's subtrees, largest first."""
    return sorted(
        ExpressionTree(node).traverse(),
        key=lambda n: ExpressionTree(n).size(),
        reverse=True,
    )


def _snap_exponent(value):
    """Return the nearest non-zero half-integer within the allowed range."""
    magnitude = min(max(round(2.0 * abs(value)) / 2.0, 0.5), MAX_SNAPPED_EXPONENT)
    return magnitude if value >= 0 else -magnitude


def repair_expression(
    tree,
    n_variables,
    X=None,
    max_depth=3,
    epsilon=DOMAIN_EPSILON,
    variable_dimensions=None,
    target_dimension=None,
):
    """Repair constants, variables, units, numerical domains, and depth.

    Args:
        variable_dimensions: One seven-component SI unit vector per input.
            Unit rules are only enforced when it is supplied.
        target_dimension: The target's unit. When supplied, the repaired root
            is converted to it.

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

    if X is not None and (X.ndim != 2 or X.shape[1] != n_variables):
        raise ValueError("X must have the expected number of features.")

    var_dims = bridge = target = None

    if variable_dimensions is not None:
        if len(variable_dimensions) != n_variables:
            raise ValueError(
                "variable_dimensions length must match n_variables."
            )
        var_dims = [normalize_dimension(d) for d in variable_dimensions]
        bridge = UnitBridge(var_dims, X)

    if target_dimension is not None:
        if var_dims is None:
            raise ValueError("target_dimension requires variable_dimensions.")
        target = normalize_dimension(target_dimension)

    repair_log = []

    def unsafe(operator, children):
        """Return whether the operator violates its numerical domain."""
        if operator not in DOMAIN_FIXES:
            return False

        if X is not None:
            values = [evaluate_node(child, X) for child in children]
        else:
            # Without data only constant operands can be judged.
            if operator == "/":
                known = isinstance(children[1], ConstantNode)
            else:
                known = all(isinstance(c, ConstantNode) for c in children)
            if not known:
                return False
            values = [
                np.array([c.value if isinstance(c, ConstantNode) else 1.0])
                for c in children
            ]

        return domain_violation(operator, values, epsilon) is not None

    def convert(node, required, max_height):
        return bridge.convert(
            node, infer_dimension(node, var_dims), required, max_height, random
        )

    def matching_subtree(node, required, operator=None):
        """Return a copy of the largest subtree with the required unit."""
        for candidate in _subtrees_by_size(node):
            if dimensions_equal(
                infer_dimension(candidate, var_dims), required
            ) and not (operator and unsafe(operator, [candidate])):
                return _clone(candidate)
        return None

    def repair_units(node, children, child_height):
        """Fix the operands of one operator so that its unit rule holds."""
        operator = node.operator
        left_dim = infer_dimension(children[0], var_dims)

        if operator in {"+", "-"}:
            children[1] = (
                convert(children[1], left_dim, child_height)
                or matching_subtree(children[1], left_dim)
                or _matching_terminal(children[0], left_dim)
            )
            repair_log.append(
                f"Repaired dimensional mismatch at '{operator}' by converting "
                f"the right operand."
            )

        elif operator == "^":
            exponent = children[1]
            if not is_dimensionless(left_dim):
                children[1] = ConstantNode(
                    _snap_exponent(exponent.value)
                    if isinstance(exponent, ConstantNode)
                    else 1.0
                )
            else:
                children[1] = (
                    convert(exponent, DIMENSIONLESS, child_height)
                    or matching_subtree(exponent, DIMENSIONLESS)
                    or ConstantNode(1.0)
                )
            repair_log.append(
                "Repaired dimensional mismatch at '^' by replacing the "
                "exponent."
            )

        else:  # sin, cos, ln, exp need a dimensionless argument
            converted = convert(children[0], DIMENSIONLESS, child_height)
            if converted is not None and unsafe(operator, [converted]):
                converted = None
            children[0] = (
                converted
                or matching_subtree(children[0], DIMENSIONLESS, operator)
                or ConstantNode(1.0 if operator == "ln" else 0.0)
            )
            repair_log.append(
                f"Repaired dimensional mismatch at '{operator}' by making "
                f"the argument dimensionless."
            )

    def _matching_terminal(left, left_dim):
        """Return a node with the left operand's unit."""
        if not isinstance(left, OperatorNode):
            return _clone(left)
        for index, dimension in enumerate(var_dims):
            if dimensions_equal(dimension, left_dim):
                return VariableNode(index)
        return _clone(left)

    def repair_node(node, depth=0):
        # An operator at max_depth would place its children below the limit.
        if depth > max_depth or (
            depth == max_depth and isinstance(node, OperatorNode)
        ):
            repair_log.append(f"Replaced subtree exceeding depth {max_depth}.")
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
                    f"Changed invalid variable X_{node.index} to X_{new_index}."
                )
                return VariableNode(new_index)
            return VariableNode(node.index)

        if not isinstance(node, OperatorNode):
            repair_log.append(
                f"Replaced unsupported node {type(node).__name__} with X_0."
            )
            return VariableNode(0)

        children = [repair_node(child, depth + 1) for child in node.children]

        if var_dims is not None:
            try:
                operator_dimension(
                    node.operator,
                    children,
                    [infer_dimension(child, var_dims) for child in children],
                )
            except DimensionError:
                repair_units(node, children, max_depth - depth - 1)

        if unsafe(node.operator, children):
            slot, value, message = DOMAIN_FIXES[node.operator]
            children[slot] = ConstantNode(value)
            repair_log.append(message)

        return OperatorNode(node.operator, children)

    def convert_root(root):
        """Give the root the target's unit, keeping as much as possible."""
        if dimensions_equal(infer_dimension(root, var_dims), target):
            return root

        for candidate in _subtrees_by_size(root):
            converted = convert(candidate, target, max_depth)
            if converted is not None:
                repair_log.append(
                    "Converted the expression to the target's unit."
                )
                return converted

        fallback = [
            VariableNode(index) for index, dimension in enumerate(var_dims)
            if dimensions_equal(dimension, target)
        ] or [
            product
            for _, powers in bridge.products(target)
            for product in (build_product(powers),)
            if _height(product) <= max_depth
        ]
        if not fallback and is_dimensionless(target):
            fallback = [ConstantNode(1.0)]
        if fallback:
            repair_log.append(
                "Replaced the expression with a terminal or product of the "
                "target's unit."
            )
            return fallback[0]

        # No product of the inputs has the target's unit: leave the tree as it
        # is, so that validation reports it as invalid.
        return root

    root = repair_node(tree.copy().root)

    if target is not None:
        root = convert_root(root)

    return ExpressionTree(root), repair_log
