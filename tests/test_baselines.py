"""Tests for the baseline interface, adapters, shared schema, and budget rule."""

import sys
import types

import numpy as np
import pytest

from src.vrc_gp.baselines.pysr_baseline import PYSR_BUDGET_MARGIN
from src.vrc_gp.baselines import (
    SymbolicRegressionBaseline,
    StandardGPBaseline,
    ParsimonyPressureGPBaseline,
    FullVRCGPBaseline,
    GPLearnBaseline,
    PySRBaseline,
    RESULT_FIELDS,
    is_gplearn_available,
    evaluate_baseline,
    run_benchmark,
)


def _make_dataset(n=120, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 5.0, size=(n, 2))
    y = 0.5 * X[:, 0] * (X[:, 1] ** 2)
    return X[:80], y[:80], X[80:100], y[80:100], X[100:], y[100:]


def test_base_interface_remains_abstract():
    with pytest.raises(TypeError):
        SymbolicRegressionBaseline()


def test_all_adapters_share_identical_get_result_keys():
    adapters = [
        StandardGPBaseline(),
        ParsimonyPressureGPBaseline(),
        FullVRCGPBaseline(),
        GPLearnBaseline(),
        PySRBaseline(),
    ]
    expected_keys = set(adapters[0].get_result().keys())
    for adapter in adapters[1:]:
        assert set(adapter.get_result().keys()) == expected_keys


def test_custom_gp_adapters_share_result_format_and_respect_budget():
    X_tr, y_tr, X_val, y_val, X_te, y_te = _make_dataset()
    budget = 200

    methods = {
        "Standard GP": StandardGPBaseline(
            population_size=20, generations=budget, max_depth=3, random_seed=42
        ),
        "Parsimony Pressure GP": ParsimonyPressureGPBaseline(
            population_size=20, generations=budget, max_depth=3, random_seed=42
        ),
        "Full VRC-GP": FullVRCGPBaseline(
            population_size=20, generations=budget, max_depth=3, random_seed=42
        ),
    }

    results = run_benchmark(
        methods=methods,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_val,
        y_val=y_val,
        X_test=X_te,
        y_test=y_te,
        max_evaluations=budget,
    )

    assert len(results) == 3
    for row in results:
        assert list(row.keys()) == RESULT_FIELDS
        assert row["status"] == "success"
        assert row["total_evaluations"] == (
            row["function_evaluations"] + row["gradient_evaluations"]
        )
        assert row["total_evaluations"] <= budget
        assert abs(row["total_evaluations"] - budget) / budget <= 0.05
        assert row["within_budget"] is True
        assert row["complexity"] >= 1
        assert np.isfinite(row["test_rmse"])
        assert np.isfinite(row["test_nrmse"])
        assert row["runtime_seconds"] >= 0.0

    full_row = next(r for r in results if r["method"] == "Full VRC-GP")
    assert full_row["invalid_rate_after_pct"] == 0.0


@pytest.mark.skipif(not is_gplearn_available(), reason="gplearn not installed")
def test_real_gplearn_baseline_matches_schema_and_budget():
    X_tr, y_tr, X_val, y_val, X_te, y_te = _make_dataset()
    budget = 400
    model = GPLearnBaseline(population_size=40, generations=20, random_seed=42)

    row = evaluate_baseline(
        name="gplearn",
        model=model,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_val,
        y_val=y_val,
        X_test=X_te,
        y_test=y_te,
        max_evaluations=budget,
    )

    assert list(row.keys()) == RESULT_FIELDS
    assert row["status"] == "success"
    assert row["total_evaluations"] == row["function_evaluations"]
    assert row["gradient_evaluations"] == 0
    assert row["total_evaluations"] <= budget
    assert abs(row["total_evaluations"] - budget) / budget <= 0.05
    assert row["within_budget"] is True
    assert np.isfinite(row["test_rmse"])
    assert row["complexity"] >= 1


def test_pysr_baseline_forwards_budget_and_matches_schema(monkeypatch):
    captured = {}
    fake_pysr = types.ModuleType("pysr")

    class FakePySRRegressor:
        def __init__(
            self,
            populations=8,
            population_size=33,
            niterations=40,
            ncycles_per_iteration=50,
            maxsize=20,
            binary_operators=None,
            unary_operators=None,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            verbosity=0,
            progress=False,
            max_evals=None,
        ):
            captured["max_evals"] = max_evals
            captured["deterministic"] = deterministic
            captured["parallelism"] = parallelism
            self.max_evals = max_evals
            self.total_evals_ = max_evals

        def fit(self, X, y):
            return self

        def get_best(self):
            return {"equation": "0.5 * x0 * x1^2", "complexity": 6}

        def predict(self, X):
            return 0.5 * X[:, 0] * (X[:, 1] ** 2)

    fake_pysr.PySRRegressor = FakePySRRegressor
    monkeypatch.setitem(sys.modules, "pysr", fake_pysr)

    X_tr, y_tr, X_val, y_val, X_te, y_te = _make_dataset()
    budget = 400
    row = evaluate_baseline(
        name="PySR",
        model=PySRBaseline(random_seed=42),
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_val,
        y_val=y_val,
        X_test=X_te,
        y_test=y_te,
        max_evaluations=budget,
    )

    assert list(row.keys()) == RESULT_FIELDS
    assert captured["max_evals"] == int(budget * (1 - PYSR_BUDGET_MARGIN))
    assert captured["deterministic"] is True
    assert captured["parallelism"] == "serial"
    assert row["status"] == "success"
    assert row["expression"] == "0.5 * x0 * x1^2"
    assert row["complexity"] == 6
    assert row["total_evaluations"] == int(budget * (1 - PYSR_BUDGET_MARGIN))
    assert row["within_budget"] is True
    assert row["test_rmse"] < 1e-12


def test_external_baselines_report_unavailable_cleanly(monkeypatch):
    monkeypatch.setitem(sys.modules, "gplearn", None)
    monkeypatch.setitem(sys.modules, "gplearn.fitness", None)
    monkeypatch.setitem(sys.modules, "gplearn.genetic", None)
    monkeypatch.setitem(sys.modules, "pysr", None)

    X_tr, y_tr, *_ = _make_dataset()

    gp_row = evaluate_baseline(
        name="gplearn",
        model=GPLearnBaseline(population_size=10, generations=5),
        X_train=X_tr,
        y_train=y_tr,
        max_evaluations=50,
    )
    pysr_row = evaluate_baseline(
        name="PySR",
        model=PySRBaseline(),
        X_train=X_tr,
        y_train=y_tr,
        max_evaluations=50,
    )

    assert gp_row["status"] == "unavailable"
    assert "gplearn" in gp_row["error"]
    assert pysr_row["status"] == "unavailable"
    assert "PySR" in pysr_row["error"]
