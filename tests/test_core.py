"""Automated tests for the VRC-GP core implementation."""

import unittest
import numpy as np

from src.vrc_gp.expression import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    ExpressionTree,
    evaluate,
)
from src.vrc_gp.expression.repair import repair_expression
from src.vrc_gp.gp.fitness import calculate_rmse, calculate_fitness
from src.vrc_gp.gp.constant_optimization import optimize_constants
from src.vrc_gp.gp.algorithm import genetic_programming


class TestExpressionEvaluation(unittest.TestCase):

    def setUp(self):
        self.X = np.array([
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
        ])

    def test_addition(self):
        tree = ExpressionTree(
            OperatorNode("+", [
                VariableNode(0),
                VariableNode(1),
            ])
        )

        predictions = evaluate(tree, self.X)

        np.testing.assert_allclose(
            predictions,
            np.array([3.0, 5.0, 7.0]),
        )

    def test_division_by_zero_is_repaired(self):
        tree = ExpressionTree(
            OperatorNode("/", [
                VariableNode(0),
                ConstantNode(0.0),
            ])
        )

        repaired, repair_log = repair_expression(
            tree,
            n_variables=2,
            X=self.X,
        )

        predictions = evaluate(repaired, self.X)

        self.assertTrue(np.all(np.isfinite(predictions)))
        self.assertTrue(len(repair_log) > 0)

    def test_invalid_variable_is_repaired(self):
        tree = ExpressionTree(
            OperatorNode("+", [
                VariableNode(0),
                VariableNode(8),
            ])
        )

        repaired, repair_log = repair_expression(
            tree,
            n_variables=2,
            X=self.X,
        )

        predictions = evaluate(repaired, self.X)

        self.assertTrue(np.all(np.isfinite(predictions)))
        self.assertTrue(len(repair_log) > 0)

    def test_pi_terminal_evaluation(self):
        tree = ExpressionTree(PiNode())
        predictions = evaluate(tree, self.X)

        np.testing.assert_allclose(
            predictions,
            np.full(self.X.shape[0], np.pi),
        )
        self.assertEqual(tree.to_string(), "pi")
        self.assertEqual(tree.size(), 1)
        self.assertEqual(tree.depth(), 0)

    def test_pi_terminal_survives_repair(self):
        tree = ExpressionTree(
            OperatorNode("*", [
                PiNode(),
                VariableNode(0),
            ])
        )

        repaired, repair_log = repair_expression(
            tree,
            n_variables=2,
            X=self.X,
        )

        predictions = evaluate(repaired, self.X)

        np.testing.assert_allclose(
            predictions,
            np.pi * self.X[:, 0],
        )
        self.assertEqual(len(repair_log), 0)


class TestComplexityAwareFitness(unittest.TestCase):

    def test_simpler_equivalent_expression_has_lower_fitness(self):
        X = np.array([
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
        ])
        y = X[:, 0] + X[:, 1]

        simple_tree = ExpressionTree(
            OperatorNode("+", [
                VariableNode(0),
                VariableNode(1),
            ])
        )

        larger_tree = ExpressionTree(
            OperatorNode("+", [
                VariableNode(0),
                OperatorNode("+", [
                    VariableNode(1),
                    ConstantNode(0.0),
                ]),
            ])
        )

        simple_fitness = calculate_fitness(
            simple_tree, X, y, complexity_weight=0.01
        )

        larger_fitness = calculate_fitness(
            larger_tree, X, y, complexity_weight=0.01
        )

        self.assertLess(simple_fitness, larger_fitness)


class TestConstantOptimization(unittest.TestCase):

    def test_constant_moves_toward_target(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(-5, 5, size=(100, 1))
        y = 2.5 * X[:, 0]

        tree = ExpressionTree(
            OperatorNode("*", [
                ConstantNode(1.0),
                VariableNode(0),
            ])
        )

        optimized = optimize_constants(
            tree, X, y, max_iterations=200
        )

        self.assertLess(
            calculate_rmse(optimized, X, y),
            calculate_rmse(tree, X, y),
        )


class TestIntegratedGeneticProgramming(unittest.TestCase):

    def test_gp_returns_valid_expression(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(-5, 5, size=(100, 2))
        y = X[:, 0] + X[:, 1]

        best_tree, best_rmse, history = genetic_programming(
            X,
            y,
            population_size=20,
            generations=5,
            max_depth=3,
            random_seed=42,
            complexity_weight=0.01,
            constant_optimization_rate=0.2,
            constant_optimization_iterations=20,
        )

        predictions = evaluate(best_tree, X) # pyright: ignore[reportArgumentType]

        self.assertTrue(np.isfinite(best_rmse))
        self.assertTrue(np.all(np.isfinite(predictions)))
        self.assertEqual(len(history), 5)
        self.assertLessEqual(best_tree.depth(), 3) # type: ignore


if __name__ == "__main__":
    unittest.main()
