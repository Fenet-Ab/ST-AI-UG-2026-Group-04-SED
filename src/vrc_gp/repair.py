"""Validity repair for symbolic expression trees."""

import numpy as np

from .nodes import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
)
from .tree import ExpressionTree
from .evaluator import evaluate_node


def repair_expression(
    tree,
    n_variables,
    X=None,
    max_depth=3,
    epsilon=1e-8,
):
    """Repair invalid constants, variables, divisions, and tree depth.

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

    repaired = tree.copy()
    repair_log = []

    def repair_node(node, depth=0):
        # Prevent excessive expression depth.
        if depth > max_depth:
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

            return OperatorNode(node.operator, children)

        repair_log.append(
            f"Replaced unsupported node {type(node).__name__} with X_0."
        )
        return VariableNode(0)

    repaired_tree = ExpressionTree(repair_node(repaired.root))

    return repaired_tree, repair_log
