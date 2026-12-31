"""Reuse of results and populations without copies."""

import numpy as np

import src.vrc_gp.gp.algorithm as algorithm
from src.vrc_gp.gp.algorithm import genetic_programming

RNG = np.random.default_rng(0)
X = RNG.uniform(1, 3, size=(100, 2))
Y = 3.7 * X[:, 0] ** 2 / X[:, 1]


def run(**options):
    return genetic_programming(
        X, Y, population_size=40, generations=10_000, max_depth=4,
        variant="full", constant_optimization_rate=0.1,
        constant_optimization_method="levenberg-marquardt",
        random_seed=0, return_diagnostics=True, **options,
    )


def test_no_expression_is_charged_twice(monkeypatch):
    """Count the RMSE calculations of the search per expression."""
    seen = []
    original = algorithm.calculate_rmse

    def recorded(tree, X, y, predictions=None):
        seen.append(str(tree))
        return original(tree, X, y, predictions=predictions)

    monkeypatch.setattr(algorithm, "calculate_rmse", recorded)
    *_, diagnostics = run(max_evaluations=800)
    assert len(seen) == len(set(seen))
    assert diagnostics["repeated_expressions"] > 0
    assert diagnostics["total_evaluations"] == 800


def test_unique_population_repeats_fewer_expressions():
    *_, free = run(max_evaluations=800)
    *_, unique = run(max_evaluations=800, unique_population=True)
    assert unique["repeated_expressions"] < free["repeated_expressions"]


def test_search_ends_when_no_new_expression_appears():
    *_, diagnostics = genetic_programming(
        X, Y, population_size=10, generations=10_000, max_depth=0,
        variant="full", constant_optimization_rate=0.0, crossover_rate=0.0,
        mutation_rate=0.0, max_evaluations=10_000, unique_population=True,
        return_diagnostics=True,
    )
    assert not diagnostics["budget_exhausted"]
    assert len(diagnostics["generation_log"]) < 100
