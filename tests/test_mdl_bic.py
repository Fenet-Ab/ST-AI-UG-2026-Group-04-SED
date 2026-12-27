import numpy as np

from src.vrc_gp.expression import (
    ConstantNode,
    ExpressionTree,
    OperatorNode,
    VariableNode,
)
from src.vrc_gp.gp.fitness import calculate_mdl_bic


def test_smaller_tree_wins_when_mse_is_equal():
    X = np.linspace(1, 5, 100).reshape(-1, 1)
    y = 2.0 * X[:, 0] + 1.0

    small_tree = ExpressionTree(
        OperatorNode(
            "+",
            [
                OperatorNode("*", [ConstantNode(2.0), VariableNode(0)]),
                ConstantNode(1.0),
            ],
        )
    )

    large_tree = ExpressionTree(
        OperatorNode(
            "+",
            [
                OperatorNode(
                    "+",
                    [
                        OperatorNode("*", [ConstantNode(2.0), VariableNode(0)]),
                        ConstantNode(1.0),
                    ],
                ),
                ConstantNode(0.0),
            ],
        )
    )

    small_score = calculate_mdl_bic(small_tree, X, y)
    large_score = calculate_mdl_bic(large_tree, X, y)

    assert small_score < large_score


def test_better_fit_can_beat_slightly_smaller_tree():
    X = np.linspace(1, 5, 100).reshape(-1, 1)
    y = 2.0 * X[:, 0] + 1.0

    smaller_tree = ExpressionTree(
        OperatorNode("*", [ConstantNode(2.1), VariableNode(0)])
    )

    larger_tree = ExpressionTree(
        OperatorNode(
            "+",
            [
                OperatorNode("*", [ConstantNode(2.0), VariableNode(0)]),
                ConstantNode(1.0),
            ],
        )
    )

    smaller_score = calculate_mdl_bic(smaller_tree, X, y)
    larger_score = calculate_mdl_bic(larger_tree, X, y)

    assert larger_score < smaller_score


def test_mdl_bic_matches_hand_calculation():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([2.0, 4.0, 6.0, 8.0])

    tree = ExpressionTree(
        OperatorNode("*", [ConstantNode(2.0), VariableNode(0)])
    )

    epsilon = 1e-12
    n = len(y)
    m = X.shape[1]
    mse = 0.0
    tree_size = tree.size()

    expected = (
        (n / 2) * np.log(mse + epsilon)
        + ((tree_size + m) / 2) * np.log(n)
    )

    actual = calculate_mdl_bic(tree, X, y, epsilon=epsilon)

    np.testing.assert_allclose(actual, expected, atol=1e-10)