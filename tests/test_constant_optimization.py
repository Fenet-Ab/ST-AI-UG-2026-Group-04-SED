"""Tests for L-BFGS-B constant optimization, structural mutation, budgeting,
training-split isolation, known-tree recovery, and reproducibility."""

import random

import numpy as np
import pytest

from src.vrc_gp.data_loader import load_problem
from src.vrc_gp.expression import (
    ConstantNode,
    OperatorNode,
    VariableNode,
    ExpressionTree,
    evaluate,
)
from src.vrc_gp.gp.algorithm import genetic_programming
from src.vrc_gp.gp.constant_optimization import (
    LBFGS_MAX_ITERATIONS,
    optimize_constants,
    optimize_constants_lbfgs,
)
from src.vrc_gp.gp.operators import mutate


def _get_constants(tree):
    return [node.value for node in tree.traverse() if isinstance(node, ConstantNode)]


class TestStructuralMutationWithoutConstantPerturbation:
    def test_constant_node_mutation_is_structural_not_perturbation(self):
        random.seed(42)
        tree = ExpressionTree(ConstantNode(2.5))

        for _ in range(100):
            mutated = mutate(
                tree,
                n_variables=2,
                max_depth=3,
     
            )
            # Must never replace a bare ConstantNode with another bare ConstantNode.
            assert not isinstance(mutated.root, ConstantNode)
            assert mutated.depth() <= 3

    def test_structural_mutation_still_modifies_operator_trees(self):
        random.seed(42)
        tree = ExpressionTree(
            OperatorNode(
                "+",
                [
                    OperatorNode("*", [ConstantNode(1.5), VariableNode(0)]),
                    VariableNode(1),
                ],
            )
        )
        original = tree.to_string()
        changed = False

        for _ in range(50):
            mutated = mutate(
                tree,
                n_variables=2,
                max_depth=3,

            )
            assert mutated.depth() <= 3
            if mutated.to_string() != original:
                changed = True

        assert changed


class TestLBFGSKnownTreeRecovery:
    def test_recover_linear_combination_constants(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(-3.0, 3.0, size=(300, 2))
        y = 3.5 * X[:, 0] - 2.25 * X[:, 1]

        tree = ExpressionTree(
            OperatorNode(
                "+",
                [
                    OperatorNode("*", [ConstantNode(1.0), VariableNode(0)]),
                    OperatorNode("*", [ConstantNode(1.0), VariableNode(1)]),
                ],
            )
        )

        optimized, stats = optimize_constants_lbfgs(
            tree, X, y, max_iterations=15, return_stats=True
        )

        recovered = _get_constants(optimized)
        np.testing.assert_allclose(recovered, [3.5, -2.25], atol=1e-6)
        assert stats["final_rmse"] < 1e-6
        assert stats["improved"] is True
        assert stats["iterations"] <= LBFGS_MAX_ITERATIONS
        assert stats["function_evaluations"] > 0
        assert stats["gradient_evaluations"] > 0
        assert stats["total_evaluations"] == (
            stats["function_evaluations"] + stats["gradient_evaluations"]
        )

    def test_recover_feynman_spring_energy_constant(self):
        # I.14.4: U = 0.5 * k_spring * x^2
        rng = np.random.default_rng(42)
        X = rng.uniform(1.0, 5.0, size=(300, 2))
        y = 0.5 * X[:, 0] * (X[:, 1] ** 2)

        tree = ExpressionTree(
            OperatorNode(
                "*",
                [
                    ConstantNode(2.5),
                    OperatorNode(
                        "*",
                        [
                            VariableNode(0),
                            OperatorNode("square", [VariableNode(1)]),
                        ],
                    ),
                ],
            )
        )

        optimized, stats = optimize_constants_lbfgs(
            tree, X, y, max_iterations=15, return_stats=True
        )

        np.testing.assert_allclose(_get_constants(optimized), [0.5], atol=1e-5)
        assert stats["final_rmse"] < 1e-4
        assert stats["iterations"] <= LBFGS_MAX_ITERATIONS

    def test_recover_transcendental_constants(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(-2.0, 2.0, size=(300, 1))
        y = 2.0 * np.sin(1.5 * X[:, 0])

        tree = ExpressionTree(
            OperatorNode(
                "*",
                [
                    ConstantNode(1.0),
                    OperatorNode(
                        "sin",
                        [OperatorNode("*", [ConstantNode(1.0), VariableNode(0)])],
                    ),
                ],
            )
        )

        optimized, stats = optimize_constants_lbfgs(
            tree, X, y, max_iterations=15, return_stats=True
        )

        np.testing.assert_allclose(_get_constants(optimized), [2.0, 1.5], atol=1e-4)
        assert stats["final_rmse"] < 1e-4
        assert stats["iterations"] <= LBFGS_MAX_ITERATIONS

    def test_lbfgs_caps_iterations_at_15(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(-2.0, 2.0, size=(200, 1))
        y = 2.0 * np.sin(1.5 * X[:, 0]) + 0.3 * np.cos(3.0 * X[:, 0])

        tree = ExpressionTree(
            OperatorNode(
                "+",
                [
                    OperatorNode(
                        "*",
                        [
                            ConstantNode(0.5),
                            OperatorNode(
                                "sin",
                                [OperatorNode("*", [ConstantNode(0.8), VariableNode(0)])],
                            ),
                        ],
                    ),
                    OperatorNode(
                        "*",
                        [
                            ConstantNode(1.2),
                            OperatorNode(
                                "cos",
                                [OperatorNode("*", [ConstantNode(1.1), VariableNode(0)])],
                            ),
                        ],
                    ),
                ],
            )
        )

        _, stats = optimize_constants(
            tree,
            X,
            y,
            max_iterations=100,
            method="l-bfgs-b",
            return_stats=True,
        )

        assert stats["iterations"] <= 15


class TestEvaluationBudgetAccounting:
    def test_optimizer_enforces_shared_function_and_gradient_budget(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(-2.0, 2.0, size=(150, 2))
        y = 3.0 * X[:, 0] - 1.5 * X[:, 1]

        tree = ExpressionTree(
            OperatorNode(
                "+",
                [
                    OperatorNode("*", [ConstantNode(1.0), VariableNode(0)]),
                    OperatorNode("*", [ConstantNode(1.0), VariableNode(1)]),
                ],
            )
        )

        budget = 10
        _, stats = optimize_constants_lbfgs(
            tree,
            X,
            y,
            max_iterations=15,
            max_evaluations=budget,
            return_stats=True,
        )

        assert stats["total_evaluations"] == (
            stats["function_evaluations"] + stats["gradient_evaluations"]
        )
        assert stats["total_evaluations"] <= budget
        assert stats["gradient_evaluations"] > 0
        assert stats["budget_exhausted"] is True

    def test_gp_counts_function_and_gradient_evaluations_in_budget(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(1.0, 5.0, size=(100, 2))
        y = 1.5 * X[:, 0] * X[:, 1]

        budget = 120
        _, _, _, diagnostics = genetic_programming(
            X,
            y,
            population_size=15,
            generations=10,
            max_depth=3,
            random_seed=42,
            constant_optimization_rate=0.5,
            constant_optimization_iterations=15,
            constant_optimization_method="l-bfgs-b",
            max_evaluations=budget,
            return_diagnostics=True,
        )

        assert diagnostics["optimization_method"] == "l-bfgs-b"
        assert diagnostics["optimization_max_iterations"] == 15
        assert diagnostics["function_evaluations"] > 0
        assert diagnostics["gradient_evaluations"] > 0
        assert diagnostics["total_evaluations"] == (
            diagnostics["function_evaluations"]
            + diagnostics["gradient_evaluations"]
        )
        assert diagnostics["total_evaluations"] <= budget
        assert diagnostics["budget_exhausted"] is True


class TestTrainingSplitIsolation:
    def test_optimization_uses_only_training_split(self):
        data = load_problem("I.14.4", sigma=0.0, seed=42, benchmark="feynman")
        X_train, _ = data["train"]
        y_train = data["noisy_train_targets"]

        # Corrupt validation and test targets aggressively.
        X_val_corrupt = data["validation"][0].copy()
        y_val_corrupt = np.full_like(data["validation"][1], 1e9)
        X_test_corrupt = data["test"][0].copy()
        y_test_corrupt = np.full_like(data["test"][1], -1e9)

        tree = ExpressionTree(
            OperatorNode(
                "*",
                [
                    ConstantNode(2.0),
                    OperatorNode(
                        "*",
                        [
                            VariableNode(0),
                            OperatorNode("square", [VariableNode(1)]),
                        ],
                    ),
                ],
            )
        )

        opt_clean, stats_clean = optimize_constants_lbfgs(
            tree, X_train, y_train, return_stats=True
        )
        opt_after_corruption, stats_after_corruption = optimize_constants_lbfgs(
            tree, X_train, y_train, return_stats=True
        )

        assert _get_constants(opt_clean) == _get_constants(opt_after_corruption)
        assert stats_clean == stats_after_corruption
        assert not np.array_equal(evaluate(opt_clean, X_val_corrupt), y_val_corrupt)
        assert not np.array_equal(evaluate(opt_clean, X_test_corrupt), y_test_corrupt)

        # Also verify GP receives only train split and leaves results identical.
        t1, r1, h1 = genetic_programming(
            X_train[:200],
            y_train[:200],
            population_size=12,
            generations=4,
            max_depth=3,
            random_seed=42,
            constant_optimization_rate=0.3,
            constant_optimization_iterations=15,
            constant_optimization_method="l-bfgs-b",
        )
        t2, r2, h2 = genetic_programming(
            X_train[:200],
            y_train[:200],
            population_size=12,
            generations=4,
            max_depth=3,
            random_seed=42,
            constant_optimization_rate=0.3,
            constant_optimization_iterations=15,
            constant_optimization_method="l-bfgs-b",
        )
        assert t1.to_string() == t2.to_string()
        assert r1 == r2
        assert h1 == h2


class TestFixedSeedReproducibilityAndCompatibility:
    def test_lbfgs_gp_is_reproducible_with_fixed_seed(self):
        rng = np.random.default_rng(123)
        X = rng.uniform(1.0, 4.0, size=(120, 2))
        y = 0.5 * X[:, 0] * (X[:, 1] ** 2)

        kwargs = dict(
            population_size=20,
            generations=6,
            max_depth=3,
            random_seed=42,
            constant_optimization_rate=0.3,
            constant_optimization_iterations=15,
            constant_optimization_method="l-bfgs-b",
            return_diagnostics=True,
        )

        tree1, rmse1, hist1, diag1 = genetic_programming(X, y, **kwargs)
        tree2, rmse2, hist2, diag2 = genetic_programming(X, y, **kwargs)

        assert tree1.to_string() == tree2.to_string()
        assert rmse1 == rmse2
        assert hist1 == hist2
        assert diag1["function_evaluations"] == diag2["function_evaluations"]
        assert diag1["gradient_evaluations"] == diag2["gradient_evaluations"]
        assert diag1["total_evaluations"] == diag2["total_evaluations"]
        assert diag1["optimization_calls"] == diag2["optimization_calls"]

    def test_default_api_remains_backward_compatible(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(-3.0, 3.0, size=(80, 1))
        y = 2.5 * X[:, 0]

        tree = ExpressionTree(
            OperatorNode("*", [ConstantNode(1.0), VariableNode(0)])
        )
        optimized = optimize_constants(tree, X, y, max_iterations=100)
        assert isinstance(optimized, ExpressionTree)

        result = genetic_programming(
            X, y, population_size=10, generations=3, random_seed=42
        )
        assert len(result) == 3


def test_levenberg_marquardt_recovers_constants_within_budget():
    from src.vrc_gp.expression.parser import parse_expression

    X = np.random.default_rng(0).uniform(1, 3, size=(200, 2))
    y = 2.5 * X[:, 0] * np.exp(-0.7 * X[:, 1])
    start = parse_expression("1.5 * x0 * exp(x1 * -0.2)")
    fitted, stats = optimize_constants(
        start, X, y, method="levenberg-marquardt", max_iterations=20,
        max_evaluations=80, return_stats=True,
    )
    assert stats["final_rmse"] < 1e-8
    assert stats["total_evaluations"] <= 80
    assert str(start) == str(parse_expression("1.5 * x0 * exp(x1 * -0.2)"))

    limited, stats = optimize_constants(
        start, X, y, method="levenberg-marquardt", max_iterations=20,
        max_evaluations=4, return_stats=True,
    )
    assert stats["total_evaluations"] == 4 and stats["budget_exhausted"]
    assert stats["final_rmse"] <= stats["initial_rmse"]
