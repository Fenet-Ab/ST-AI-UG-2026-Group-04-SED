"""Unit conversion, target-unit repair, and the constants it may tune."""

import random

import numpy as np
import pytest

from src.vrc_gp.data_loader import list_problems, load_problem, load_units
from src.vrc_gp.expression import (
    ConstantNode,
    ExpressionTree,
    OperatorNode,
    VariableNode,
)
from src.vrc_gp.expression.repair import repair_expression
from src.vrc_gp.expression.unit_bridge import UnitBridge
from src.vrc_gp.expression.units import DimensionError, infer_dimension
from src.vrc_gp.expression.validation import validate_expression
from src.vrc_gp.gp.algorithm import genetic_programming
from src.vrc_gp.gp.constant_optimization import (
    eligible_constants,
    optimize_constants,
)
from src.vrc_gp.gp.initialization import initialize_population


# Kinetic energy: X_0 = mass, X_1 = speed, y = energy.
MASS = (0, 1, 0, 0, 0, 0, 0)
SPEED = (1, 0, -1, 0, 0, 0, 0)
ENERGY = (2, 1, -2, 0, 0, 0, 0)
UNITS = [MASS, SPEED]


@pytest.fixture
def X():
    return np.random.default_rng(0).uniform(1.0, 5.0, size=(150, 2))


def tree(operator, *children):
    return ExpressionTree(OperatorNode(operator, list(children)))


def check(expression, X, max_depth=5):
    return validate_expression(
        expression, X, max_depth=max_depth,
        variable_dimensions=UNITS, target_dimension=ENERGY,
    )


def test_consistent_tree_with_wrong_output_unit_is_invalid(X):
    momentum = tree("*", VariableNode(0), VariableNode(1))
    assert validate_expression(momentum, X, variable_dimensions=UNITS)["is_valid"]
    assert check(momentum, X)["errors"] == ["wrong_output_dimension"]


def test_root_repair_converts_and_keeps_the_expression(X):
    random.seed(0)
    momentum = tree("*", VariableNode(0), VariableNode(1))
    repaired, log = repair_expression(
        momentum, 2, X, max_depth=5,
        variable_dimensions=UNITS, target_dimension=ENERGY,
    )
    assert log and check(repaired, X)["is_valid"]
    assert "(X_0 * X_1)" in str(repaired)


def test_sum_repair_converts_the_operand_instead_of_deleting_it(X):
    # speed + 2.5 * speed is what remains when a bare constant is added.
    random.seed(0)
    repaired, _ = repair_expression(
        tree("+", VariableNode(1), ConstantNode(2.5)), 2, X, max_depth=5,
        variable_dimensions=UNITS,
    )
    assert "2.5" in str(repaired) and str(repaired).count("X_1") == 2


@pytest.mark.parametrize("name", ["I.32.5", "III.19.51", "I.9.18", "I.40.1"])
def test_repair_always_reaches_the_target_unit(name):
    X = load_problem(name, 0.0, 0)["train"][0][:200]
    units, target = load_units(name, "feynman")
    random.seed(1)
    for candidate in initialize_population(60, len(units), max_depth=5):
        repaired, _ = repair_expression(
            candidate, len(units), X, max_depth=5,
            variable_dimensions=units, target_dimension=target,
        )
        result = validate_expression(
            repaired, X, max_depth=5,
            variable_dimensions=units, target_dimension=target,
        )
        assert result["is_valid"], (str(candidate), str(repaired), result)


def test_every_feynman_target_unit_is_reachable():
    unreachable = []
    for name in list_problems("feynman"):
        units, target = load_units(name, "feynman")
        if any(target) and not UnitBridge(units).products(target):
            unreachable.append(name)
    assert unreachable == []


def test_bridge_never_divides_by_or_roots_unsafe_variables():
    # X_0 crosses zero, so it may only appear in numerators, unrooted.
    X = np.array([[-1.0, 1.0], [0.0, 2.0], [1.0, 3.0]])
    bridge = UnitBridge([MASS, SPEED], X)
    assert bridge.products((0, -1, 0, 0, 0, 0, 0)) == ()
    assert bridge.products((0, 0.5, 0, 0, 0, 0, 0)) == ()
    assert bridge.products((-1, 0, 1, 0, 0, 0, 0)) != ()


def test_valid_trees_are_left_untouched(X):
    energy = tree("*", VariableNode(0), OperatorNode("square", [VariableNode(1)]))
    repaired, log = repair_expression(
        energy, 2, X, max_depth=5,
        variable_dimensions=UNITS, target_dimension=ENERGY,
    )
    assert log == [] and str(repaired) == str(energy)


def test_unit_bearing_base_needs_half_integer_exponent(X):
    power = tree("^", VariableNode(1), ConstantNode(1.667))
    with pytest.raises(DimensionError):
        infer_dimension(power.root, UNITS)
    repaired, _ = repair_expression(power, 2, X, variable_dimensions=UNITS)
    assert str(repaired) == "(X_1 ^ 1.5)"


def test_constant_tuning_never_changes_units(X):
    y = 0.5 * X[:, 0] * X[:, 1] ** 2
    start = tree(
        "*", ConstantNode(1.0),
        OperatorNode("^", [VariableNode(1), ConstantNode(2.0)]),
    )
    assert [c.value for c in eligible_constants(start, UNITS)] == [1.0]
    assert len(eligible_constants(start)) == 2
    tuned = optimize_constants(
        start, X, y, method="l-bfgs-b", variable_dimensions=UNITS
    )
    assert "^ 2.0" in str(tuned) and "(1.0 *" not in str(tuned)


def test_search_with_target_unit_returns_the_target_unit(X):
    y = 0.5 * X[:, 0] * X[:, 1] ** 2
    best, rmse, _, diagnostics = genetic_programming(
        X, y, population_size=30, generations=20, max_depth=4, variant="full",
        constant_optimization_method="l-bfgs-b",
        variable_dimensions=UNITS, target_dimension=ENERGY,
        random_seed=3, return_diagnostics=True,
    )
    assert check(best, X, max_depth=4)["is_valid"]
    assert diagnostics["invalid_after_repair"] == 0
    assert rmse < 1e-3 * np.std(y)


def test_rejected_trees_cost_no_evaluations_and_never_win(X):
    y = X[:, 0] * X[:, 1] ** 2
    best, _, _, diagnostics = genetic_programming(
        X, y, population_size=40, generations=6, max_depth=4,
        variant="complexity_only", reject_invalid=True,
        constant_optimization_rate=0.0,
        variable_dimensions=UNITS, target_dimension=ENERGY,
        random_seed=1, return_diagnostics=True,
    )
    assert check(best, X, max_depth=4)["is_valid"]
    assert diagnostics["function_evaluations"] < 40 * 6


def test_unreachable_target_unit_is_reported_before_searching():
    # The target needs 1/X_0, but X_0 crosses zero in the training data.
    X = np.array([[-1.0, 1.0], [0.0, 2.0], [1.0, 3.0]])
    with pytest.raises(ValueError, match="target's unit"):
        genetic_programming(
            X, np.ones(3), population_size=4, generations=1, variant="full",
            variable_dimensions=UNITS, target_dimension=(0, -1, 0, 0, 0, 0, 0),
        )
