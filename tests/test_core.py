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
from src.vrc_gp.expression.validation import validate_expression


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

class TestExpressionValidation(unittest.TestCase):

    def setUp(self):
        self.X = np.array([
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
        ])

    def test_valid_expression_is_detected(self):
        tree = ExpressionTree(
            OperatorNode("+", [
                VariableNode(0),
                VariableNode(1),
            ])
        )

        result = validate_expression(tree, self.X)

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["errors"], [])

    def test_unsafe_division_is_detected(self):
        tree = ExpressionTree(
            OperatorNode("/", [
                VariableNode(0),
                ConstantNode(0.0),
            ])
        )

        result = validate_expression(tree, self.X)

        self.assertFalse(result["is_valid"])
        self.assertIn("unsafe_division", result["errors"])

    def test_repair_changes_invalid_expression_to_valid(self):
        tree = ExpressionTree(
            OperatorNode("/", [
                VariableNode(0),
                ConstantNode(0.0),
            ])
        )

        repaired, _ = repair_expression(
            tree,
            n_variables=self.X.shape[1],
            X=self.X,
        )

        result = validate_expression(repaired, self.X)

        self.assertTrue(result["is_valid"])


class TestPowerOperator(unittest.TestCase):

    def setUp(self):
        self.X_pos = np.array([
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
        ])
        self.X_mixed = np.array([
            [-2.0, 0.5],
            [0.0, -1.0],
            [3.0, 2.0],
        ])

    def test_integer_and_variable_power_evaluation(self):
        for exp in (2, 3, 4):
            tree = ExpressionTree(
                OperatorNode("^", [
                    VariableNode(0),
                    ConstantNode(exp),
                ])
            )
            np.testing.assert_allclose(
                evaluate(tree, self.X_pos),
                self.X_pos[:, 0] ** exp,
            )

        general_tree = ExpressionTree(
            OperatorNode("^", [
                VariableNode(0),
                VariableNode(1),
            ])
        )
        np.testing.assert_allclose(
            evaluate(general_tree, self.X_pos),
            self.X_pos[:, 0] ** self.X_pos[:, 1],
        )
        self.assertEqual(general_tree.to_string(), "(X_0 ^ X_1)")

    def test_negative_base_with_integer_exponent_is_valid(self):
        X = np.array([[-2.0, 1.0], [3.0, 2.0]])
        tree = ExpressionTree(
            OperatorNode("^", [
                VariableNode(0),
                ConstantNode(3.0),
            ])
        )
        result = validate_expression(tree, X)
        self.assertTrue(result["is_valid"])
        np.testing.assert_allclose(evaluate(tree, X), np.array([-8.0, 27.0]))

    def test_negative_base_with_fractional_exponent_detected_and_repaired(self):
        tree = ExpressionTree(
            OperatorNode("^", [
                VariableNode(0),
                ConstantNode(0.5),
            ])
        )
        result = validate_expression(tree, self.X_mixed)
        self.assertFalse(result["is_valid"])
        self.assertIn("unsafe_power", result["errors"])

        repaired, log = repair_expression(
            tree,
            n_variables=self.X_mixed.shape[1],
            X=self.X_mixed,
        )
        self.assertTrue(len(log) > 0)
        self.assertTrue(validate_expression(repaired, self.X_mixed)["is_valid"])
        self.assertTrue(np.all(np.isfinite(evaluate(repaired, self.X_mixed))))

    def test_zero_base_negative_exponent_detected_and_repaired(self):
        tree = ExpressionTree(
            OperatorNode("^", [
                ConstantNode(0.0),
                ConstantNode(-1.0),
            ])
        )
        result = validate_expression(tree, self.X_pos)
        self.assertFalse(result["is_valid"])
        self.assertIn("unsafe_power", result["errors"])

        repaired, log = repair_expression(
            tree,
            n_variables=self.X_pos.shape[1],
        )
        self.assertTrue(len(log) > 0)
        self.assertTrue(validate_expression(repaired, self.X_pos)["is_valid"])

    def test_overflow_power_detected_and_repaired(self):
        tree = ExpressionTree(
            OperatorNode("^", [
                ConstantNode(10.0),
                ConstantNode(1000.0),
            ])
        )
        result = validate_expression(tree, self.X_pos)
        self.assertFalse(result["is_valid"])
        self.assertIn("unsafe_power", result["errors"])

        repaired, log = repair_expression(
            tree,
            n_variables=self.X_pos.shape[1],
            X=self.X_pos,
        )
        self.assertTrue(len(log) > 0)
        self.assertTrue(validate_expression(repaired, self.X_pos)["is_valid"])

    def test_initialization_generates_power_expressions(self):
        import random
        from src.vrc_gp.gp.initialization import initialize_population

        random.seed(42)
        population = initialize_population(
            population_size=120,
            n_variables=2,
            max_depth=3,
        )

        has_int_power = False
        has_general_power = False

        for tree in population:
            self.assertLessEqual(tree.depth(), 3)
            for node in tree.traverse():
                if isinstance(node, OperatorNode) and node.operator == "^":
                    if (
                        isinstance(node.children[1], ConstantNode)
                        and node.children[1].value in (2.0, 3.0, 4.0)
                    ):
                        has_int_power = True
                    else:
                        has_general_power = True

        self.assertTrue(has_int_power)
        self.assertTrue(has_general_power)


class TestNguyenUnaryOperators(unittest.TestCase):

    def setUp(self):
        self.X_pos = np.array([
            [1.0, 2.0],
            [2.0, 3.0],
            [4.0, 5.0],
        ])
        self.X_mixed = np.array([
            [-1.0, 0.0],
            [0.0, 1.0],
            [2.0, 4.0],
        ])

    def test_evaluation_and_formatting(self):
        cases = [
            ("sin", np.sin, "sin(X_0)"),
            ("cos", np.cos, "cos(X_0)"),
            ("ln", np.log, "ln(X_0)"),
            ("sqrt", np.sqrt, "sqrt(X_0)"),
        ]
        for op, fn, expected_str in cases:
            tree = ExpressionTree(OperatorNode(op, [VariableNode(0)]))
            np.testing.assert_allclose(
                evaluate(tree, self.X_pos),
                fn(self.X_pos[:, 0]),
            )
            self.assertEqual(tree.to_string(), expected_str)
            self.assertTrue(validate_expression(tree, self.X_pos)["is_valid"])

    def test_sqrt_zero_is_valid(self):
        X = np.array([[0.0], [1.0], [4.0]])
        tree = ExpressionTree(OperatorNode("sqrt", [VariableNode(0)]))
        result = validate_expression(tree, X)
        self.assertTrue(result["is_valid"])
        np.testing.assert_allclose(evaluate(tree, X), np.array([0.0, 1.0, 2.0]))

    def test_ln_non_positive_detected_and_repaired(self):
        tree = ExpressionTree(OperatorNode("ln", [VariableNode(0)]))
        result = validate_expression(tree, self.X_mixed)
        self.assertFalse(result["is_valid"])
        self.assertIn("unsafe_ln", result["errors"])

        repaired, log = repair_expression(
            tree,
            n_variables=self.X_mixed.shape[1],
            X=self.X_mixed,
        )
        self.assertTrue(len(log) > 0)
        self.assertTrue(validate_expression(repaired, self.X_mixed)["is_valid"])
        np.testing.assert_allclose(
            evaluate(repaired, self.X_mixed),
            np.zeros(len(self.X_mixed)),
        )

    def test_sqrt_negative_detected_and_repaired(self):
        tree = ExpressionTree(OperatorNode("sqrt", [VariableNode(0)]))
        result = validate_expression(tree, self.X_mixed)
        self.assertFalse(result["is_valid"])
        self.assertIn("unsafe_sqrt", result["errors"])

        repaired, log = repair_expression(
            tree,
            n_variables=self.X_mixed.shape[1],
            X=self.X_mixed,
        )
        self.assertTrue(len(log) > 0)
        self.assertTrue(validate_expression(repaired, self.X_mixed)["is_valid"])
        self.assertTrue(np.all(np.isfinite(evaluate(repaired, self.X_mixed))))

    def test_static_constant_domain_repair(self):
        ln_tree = ExpressionTree(OperatorNode("ln", [ConstantNode(0.0)]))
        repaired_ln, log_ln = repair_expression(ln_tree, n_variables=1)
        self.assertTrue(len(log_ln) > 0)
        self.assertTrue(validate_expression(repaired_ln, self.X_pos)["is_valid"])

        sqrt_tree = ExpressionTree(OperatorNode("sqrt", [ConstantNode(-4.0)]))
        repaired_sqrt, log_sqrt = repair_expression(sqrt_tree, n_variables=1)
        self.assertTrue(len(log_sqrt) > 0)
        self.assertTrue(validate_expression(repaired_sqrt, self.X_pos)["is_valid"])

    def test_initialization_generates_all_new_unary_operators(self):
        import random
        from src.vrc_gp.gp.initialization import initialize_population

        random.seed(42)
        population = initialize_population(
            population_size=200,
            n_variables=2,
            max_depth=3,
        )

        seen_ops = set()
        for tree in population:
            self.assertLessEqual(tree.depth(), 3)
            for node in tree.traverse():
                if isinstance(node, OperatorNode):
                    seen_ops.add(node.operator)

        for op in ("sin", "cos", "ln", "sqrt"):
            self.assertIn(op, seen_ops)

    def test_initialize_population_respects_small_max_depth(self):
        import random
        from src.vrc_gp.gp.initialization import initialize_population

        random.seed(42)
        for n_vars, max_depth in [(2, 2), (4, 4), (6, 5)]:
            pop = initialize_population(
                population_size=30,
                n_variables=n_vars,
                max_depth=max_depth,
            )
            self.assertEqual(len(pop), 30)
            for tree in pop:
                self.assertLessEqual(tree.depth(), max_depth)


class TestSafeOperatorsAndDimensionalRepair(unittest.TestCase):

    def setUp(self):
        # I.12.1: X_0 = mu (dimensionless), X_1 = Nn (Force: L*M*T^-2)
        self.mu_dim = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.nn_dim = (1.0, 1.0, -2.0, 0.0, 0.0, 0.0, 0.0)
        self.var_dims = [self.mu_dim, self.nn_dim]
        self.X_stress = np.array([
            [-3.0, 0.0],
            [0.0, -2.0],
            [1e-12, 1000.0],
            [2.0, 3.0],
        ])

    def test_safe_operators_never_produce_nan_or_inf(self):
        trees = [
            ExpressionTree(OperatorNode("/", [VariableNode(0), ConstantNode(0.0)])),
            ExpressionTree(OperatorNode("/", [VariableNode(0), ConstantNode(1e-12)])),
            ExpressionTree(OperatorNode("ln", [VariableNode(0)])),
            ExpressionTree(OperatorNode("sqrt", [VariableNode(0)])),
            ExpressionTree(OperatorNode("exp", [VariableNode(1)])),
            ExpressionTree(OperatorNode("exp", [ConstantNode(10000.0)])),
            ExpressionTree(OperatorNode("^", [VariableNode(0), ConstantNode(0.5)])),
            ExpressionTree(OperatorNode("^", [ConstantNode(0.0), ConstantNode(-2.0)])),
        ]
        for tree in trees:
            preds = evaluate(tree, self.X_stress)
            self.assertTrue(
                np.all(np.isfinite(preds)),
                f"Non-finite output for {tree}: {preds}",
            )

    def test_mu_plus_nn_repairs_to_mu_plus_mu(self):
        tree = ExpressionTree(
            OperatorNode("+", [VariableNode(0), VariableNode(1)])
        )
        before = validate_expression(
            tree, self.X_stress, variable_dimensions=self.var_dims
        )
        self.assertFalse(before["is_valid"])
        self.assertIn("dimensional_error", before["errors"])

        repaired, log = repair_expression(
            tree,
            n_variables=2,
            X=self.X_stress,
            variable_dimensions=self.var_dims,
        )
        self.assertTrue(len(log) > 0)
        self.assertEqual(repaired.to_string(), "(X_0 + X_0)")
        self.assertTrue(
            validate_expression(
                repaired, self.X_stress, variable_dimensions=self.var_dims
            )["is_valid"]
        )

    def test_nested_dimensional_repair_preserves_structure(self):
        # ln(mu + Nn) -> ln(mu + mu) (and then domain-safe on X_pos)
        X_pos = np.array([[1.0, 2.0], [2.0, 3.0]])
        tree = ExpressionTree(
            OperatorNode(
                "ln",
                [OperatorNode("+", [VariableNode(0), VariableNode(1)])],
            )
        )
        repaired, log = repair_expression(
            tree,
            n_variables=2,
            X=X_pos,
            variable_dimensions=self.var_dims,
        )
        self.assertTrue(len(log) > 0)
        self.assertEqual(repaired.to_string(), "ln((X_0 + X_0))")
        self.assertTrue(
            validate_expression(
                repaired, X_pos, variable_dimensions=self.var_dims
            )["is_valid"]
        )

    def test_exp_overflow_and_dimension_repair(self):
        # exp(Nn) with Nn = 1000.0 -> dimensional + overflow safe
        tree = ExpressionTree(OperatorNode("exp", [VariableNode(1)]))
        before = validate_expression(
            tree, self.X_stress, variable_dimensions=self.var_dims
        )
        self.assertFalse(before["is_valid"])
        self.assertIn("dimensional_error", before["errors"])
        self.assertIn("unsafe_exp", before["errors"])

        repaired, log = repair_expression(
            tree,
            n_variables=2,
            X=self.X_stress,
            variable_dimensions=self.var_dims,
        )
        self.assertTrue(len(log) > 0)
        self.assertTrue(
            validate_expression(
                repaired, self.X_stress, variable_dimensions=self.var_dims
            )["is_valid"]
        )

    def test_dimensionless_base_with_pi_exponent_is_valid(self):
        from src.vrc_gp.expression.units import infer_dimension
        X_pos = np.array([[2.0, 3.0]])
        tree = ExpressionTree(
            OperatorNode(
                "^",
                [
                    OperatorNode("-", [PiNode(), ConstantNode(1.0)]),
                    PiNode(),
                ],
            )
        )
        dim = infer_dimension(tree.root, self.var_dims)
        self.assertEqual(dim, self.mu_dim)
        self.assertTrue(
            validate_expression(
                tree, X_pos, variable_dimensions=self.var_dims
            )["is_valid"]
        )

    def test_gp_integration_records_dimensional_repair_diagnostics(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(1.0, 5.0, size=(120, 2))
        y = X[:, 0] * X[:, 1]

        best_tree, best_rmse, history, diagnostics = genetic_programming(
            X,
            y,
            population_size=30,
            generations=10,
            max_depth=3,
            use_repair=True,
            random_seed=42,
            return_diagnostics=True,
            variable_dimensions=self.var_dims,
        )

        self.assertEqual(diagnostics["invalid_after_repair"], 0)
        if diagnostics["invalid_before_repair"] > 0:
            self.assertEqual(diagnostics["repair_success_rate"], 100.0)
        self.assertTrue(
            validate_expression(
                best_tree,
                X,
                max_depth=3,
                variable_dimensions=self.var_dims,
            )["is_valid"]
        )
        self.assertTrue(np.all(np.isfinite(evaluate(best_tree, X))))


if __name__ == "__main__":
    unittest.main()
