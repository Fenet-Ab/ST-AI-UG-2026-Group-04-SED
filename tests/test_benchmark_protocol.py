"""Shared measurement protocol: parsing, recovery, units, and the registry."""


import random

import numpy as np
import pytest

from configs.benchmark_methods import (
    ABLATION_METHODS,
    CONTAINER_METHODS,
    JULIA_METHODS,
    METHOD_NAMES,
    create_method,
)
from scripts.analyze_symbolic_recovery import load_ground_truth
from scripts.run_full_baseline_benchmark import (
    run_task_phase,
    scan_existing_results,
)
from src.vrc_gp.baselines import RESULT_FIELDS, evaluate_baseline
from src.vrc_gp.baselines.pysr_baseline import unit_string
from src.vrc_gp.baselines.runner import _equals_up_to_constant
from src.vrc_gp.data_loader import load_problem, load_units
from src.vrc_gp.expression import (
    ConstantNode,
    ExpressionTree,
    OperatorNode,
    VariableNode,
    evaluate,
)
from src.vrc_gp.expression.parser import parse_expression
from src.vrc_gp.gp.initialization import initialize_population


@pytest.mark.parametrize("text, size", [
    ("((X_0 * X_1) + sin(X_0))", 6),
    ("add(mul(X0, X1), sin(X0))", 6),
    ("x0 * x1 + sin(x0)", 6),
    ("X_0 ^ -1.5", 3),
    ("(X_0)^2", 2),
    ("square(x0)", 2),
    ("x0 ^ 2.0", 2),
    ("-0.5 * x1", 3),
    ("-x1", 3),
    ("pow(X0, 3.0)", 3),
    ("log(square(x2))", 3),
])
def test_dialects_share_one_node_count(text, size):
    assert parse_expression(text).size() == size


def test_parsed_expression_keeps_its_values():
    X = np.random.default_rng(0).uniform(1, 2, size=(20, 2))
    values = evaluate(parse_expression("-x0^2 + log(x1) / 3e-1"), X)
    np.testing.assert_allclose(values, -X[:, 0] ** 2 + np.log(X[:, 1]) / 0.3)


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError):
        parse_expression("tanh(x0)")


def test_ground_truth_unary_minus_is_not_a_variable():
    for name in ("I.40.1", "I.6.2a", "II.15.4", "III.21.20"):
        names = {str(symbol) for symbol in load_ground_truth("feynman", name).free_symbols}
        assert all(symbol.startswith("X_") for symbol in names)


def test_recovery_allows_one_constant_but_not_an_approximation():
    truth = np.linspace(1, 3, 50) ** 2
    assert _equals_up_to_constant(truth, truth)
    assert _equals_up_to_constant(truth + 4.0, truth)
    assert _equals_up_to_constant(truth * 7.0, truth)
    assert not _equals_up_to_constant(4 * np.linspace(1, 3, 50) - 3, truth)
    assert not _equals_up_to_constant(np.full(50, np.nan), truth)


def test_unit_strings():
    assert unit_string((1, 1, -2, 0, 0, 0, 0)) == "m^1 * kg^1 * s^-2"
    assert unit_string((0.5, 0, 0, 0, 0, 0, 0)) == "m^(0.5)"
    assert unit_string((0,) * 7) == ""


@pytest.mark.parametrize("method", [
    name for name in METHOD_NAMES
    if name not in JULIA_METHODS | CONTAINER_METHODS
])
def test_registered_methods_respect_the_budget_and_schema(method):
    data = load_problem("I.14.3", 0.0, 0)
    units, target = load_units("I.14.3", "feynman")
    row = evaluate_baseline(
        name=method,
        model=create_method(method, 0, 300, units, target),
        X_train=data["train"][0][:400],
        y_train=data["train"][1][:400],
        X_test=data["test"][0],
        y_test=data["test"][1],
        X_extrapolation=data["extrapolation"][0],
        y_extrapolation=data["extrapolation"][1],
        max_evaluations=300,
        variable_dimensions=units,
        target_dimension=target,
    )
    assert list(row) == RESULT_FIELDS
    assert row["status"] == "success", row["error"]
    assert row["within_budget"], row["total_evaluations"]
    assert isinstance(row["recovered"], bool)
    assert isinstance(row["matches_target_unit"], bool)
    if method in ("Full VRC-GP", "VRC-GP, linear size penalty"):
        assert row["matches_target_unit"]


def test_each_ablation_differs_from_the_full_method():
    units, target = load_units("I.14.3", "feynman")
    full = vars(create_method("Full VRC-GP", 0, 300, units, target))
    for name in ABLATION_METHODS:
        variant = vars(create_method(name, 0, 300, units, target))
        assert any(
            variant[key] != full[key]
            for key in ("variant", "reject_invalid", "target_dimension",
                        "constant_optimization_rate",
                        "constant_optimization_method", "unique_population")
        ), name


@pytest.mark.parametrize("base", [
    OperatorNode("square", [VariableNode(0)]),
    ConstantNode(-5.0),
])
def test_printed_power_is_parsed_back_to_the_same_tree(base):
    tree = ExpressionTree(OperatorNode("^", [base, ConstantNode(3.0)]))
    parsed = parse_expression(str(tree))
    X = np.array([[1.5], [2.0]])
    assert parsed.size() == tree.size()
    np.testing.assert_allclose(evaluate(parsed, X), evaluate(tree, X))


def test_random_trees_survive_printing_and_parsing():
    random.seed(0)
    X = np.random.default_rng(0).uniform(1, 2, size=(20, 3))
    for tree in initialize_population(300, 3, max_depth=5):
        parsed = parse_expression(str(tree))
        # x ^ 2.0 is counted like square(x), one node less.
        squares = str(tree).count("^ 2.0)")
        assert parsed.size() == tree.size() - squares, str(tree)
        np.testing.assert_allclose(evaluate(parsed, X), evaluate(tree, X))


def _write_results(tmp_path, generation_text):
    results = tmp_path / "results.csv"
    generations = tmp_path / "generations.csv"
    header = "benchmark,equation,noise_sigma,seed,method"
    results.write_text(
        f"{header},status\n"
        "feynman,A,0.0,0,GP,success\n"
        "feynman,B,0.0,0,GP,failed\n"
        "feynman,C,0.0,0,GP,succ"
    )
    generations.write_text(f"{header},generation\n{generation_text}")
    return results, generations


def test_resuming_removes_rows_cut_off_by_an_interrupted_write(tmp_path):
    results, generations = _write_results(
        tmp_path,
        "feynman,A,0.0,0,GP,1\n"
        "feynman,A,0.feynman,A,0.0,0,GP,2\n"
        "feynman,A,0.0,0,GP,3\n"
        "feynman,B,0.0,0,GP,1\n",
    )
    completed, _, logged, rows, generation_rows, removed = (
        scan_existing_results(results, generations, budget=10)
    )
    assert completed == logged == {("feynman", "A", 0.0, 0, "GP")}
    assert (rows, generation_rows, removed) == (2, 2, 3)
    assert results.read_text().endswith("GP,failed\n")


def test_a_failed_save_stops_the_run():
    """A full disk must not be recorded as a failure of the method."""
    recorded = []

    def full_disk(payload):
        recorded.append(payload["result"]["status"])
        raise OSError(28, "No space left on device")

    with pytest.raises(OSError):
        run_task_phase(
            phase_name="test",
            phase_tasks=[("feynman", "A", 0.0, 0, "GP", 10, 10)],
            max_workers=1, worker_max_tasks=5, timeout_seconds=30,
            record_callback=full_disk, stop_limit_reached=lambda: False,
        )
    assert len(recorded) == 1
