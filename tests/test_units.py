
import unittest
import numpy as np

from src.vrc_gp.expression.nodes import (
    VariableNode,
    OperatorNode,
)
from src.vrc_gp.expression.tree import ExpressionTree
from src.vrc_gp.expression.validation import (
    validate_expression,
    is_valid,
)


class TestDimensionalValidation(unittest.TestCase):

    def setUp(self):
        # mu is dimensionless.
        self.mu = [0, 0, 0, 0, 0, 0, 0]

        # Nn has dimensions of force: M * L / T^2.
        self.Nn = [1, 1, -2, 0, 0, 0, 0]

        self.dimensions = [self.mu, self.Nn]

        self.X = np.array([
            [0.5, 10.0],
            [0.8, 20.0],
            [1.0, 30.0],
        ])

    def make_tree(self, operator):
        return ExpressionTree(
            OperatorNode(
                operator,
                [VariableNode(0), VariableNode(1)]
            )
        )

    def test_mu_plus_force_is_invalid(self):
        tree = self.make_tree("+")
        result = validate_expression(
            tree, self.X,
            variable_dimensions=self.dimensions
        )

        self.assertFalse(result["is_valid"])
        self.assertIn("dimensional_error", result["errors"])

    def test_mu_times_force_is_valid(self):
        tree = self.make_tree("*")
        result = validate_expression(
            tree, self.X,
            variable_dimensions=self.dimensions
        )

        self.assertTrue(result["is_valid"])

    def test_sin_force_is_invalid(self):
        tree = ExpressionTree(
            OperatorNode("sin", [VariableNode(1)])
        )

        self.assertFalse(
            is_valid(tree, self.X, self.dimensions)
        )

    def test_sin_mu_is_valid(self):
        tree = ExpressionTree(
            OperatorNode("sin", [VariableNode(0)])
        )

        self.assertTrue(
            is_valid(tree, self.X, self.dimensions)
        )


if __name__ == "__main__":
    unittest.main()


def test_rounding_error_of_an_exponent_does_not_enter_the_unit():
    from src.vrc_gp.expression.nodes import (
        ConstantNode, OperatorNode, VariableNode,
    )
    from src.vrc_gp.expression.units import infer_dimension

    # 3 * 4e-10 exceeds the comparison tolerance of 1e-9.
    base_unit = (-3.0, 1.0, 4.0, 2.0, 0.0, 0.0, 0.0)
    power = OperatorNode("^", [VariableNode(0), ConstantNode(-4.0e-10)])
    sine = OperatorNode("sin", [power])
    assert infer_dimension(power, [base_unit]) == (0.0,) * 7
    assert infer_dimension(sine, [base_unit]) == (0.0,) * 7
