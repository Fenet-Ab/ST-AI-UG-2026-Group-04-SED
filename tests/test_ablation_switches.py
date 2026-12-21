"""Tests for Step 5 ablation switches: vanilla, repair_only, complexity_only, full."""

import numpy as np
import pytest

from configs.ablation_config import ABLATION_VARIANTS
from src.vrc_gp.gp.algorithm import genetic_programming


def _make_i12_1_data(n=120, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 5.0, size=(n, 2))
    y = X[:, 0] * X[:, 1]
    # I.12.1: X_0 = mu (dimensionless), X_1 = Nn (Force)
    var_dims = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 1.0, -2.0, 0.0, 0.0, 0.0, 0.0),
    ]
    return X, y, var_dims


def test_ablation_variant_flags_match_specification():
    assert ABLATION_VARIANTS["vanilla"]["use_repair"] is False
    assert ABLATION_VARIANTS["vanilla"]["use_complexity"] is False
    assert ABLATION_VARIANTS["vanilla"]["complexity_metric"] == "none"

    assert ABLATION_VARIANTS["repair_only"]["use_repair"] is True
    assert ABLATION_VARIANTS["repair_only"]["use_complexity"] is False
    assert ABLATION_VARIANTS["repair_only"]["complexity_metric"] == "none"

    assert ABLATION_VARIANTS["complexity_only"]["use_repair"] is False
    assert ABLATION_VARIANTS["complexity_only"]["use_complexity"] is True
    assert ABLATION_VARIANTS["complexity_only"]["complexity_metric"] == "mdl_bic"

    assert ABLATION_VARIANTS["full"]["use_repair"] is True
    assert ABLATION_VARIANTS["full"]["use_complexity"] is True
    assert ABLATION_VARIANTS["full"]["complexity_metric"] == "mdl_bic"


@pytest.mark.parametrize(
    "variant", ["vanilla", "repair_only", "complexity_only", "full"]
)
def test_all_four_variants_run_and_record_flags(variant):
    X, y, var_dims = _make_i12_1_data()
    expected = ABLATION_VARIANTS[variant]

    _, rmse, history, diag = genetic_programming(
        X,
        y,
        population_size=16,
        generations=4,
        max_depth=3,
        random_seed=42,
        variant=variant,
        variable_dimensions=var_dims,
        constant_optimization_method="l-bfgs-b",
        constant_optimization_iterations=15,
        constant_optimization_rate=0.2,
        return_diagnostics=True,
    )

    assert np.isfinite(rmse)
    assert len(history) == 4
    assert diag["variant"] == variant
    assert diag["use_repair"] is expected["use_repair"]
    assert diag["use_complexity"] is expected["use_complexity"]
    assert diag["complexity_metric"] == expected["complexity_metric"]


def test_full_variant_has_lower_invalid_rate_than_vanilla():
    X, y, var_dims = _make_i12_1_data(n=150, seed=7)
    common = dict(
        population_size=24,
        generations=6,
        max_depth=3,
        random_seed=7,
        variable_dimensions=var_dims,
        constant_optimization_method="l-bfgs-b",
        constant_optimization_iterations=15,
        constant_optimization_rate=0.2,
        return_diagnostics=True,
    )

    _, _, _, vanilla_diag = genetic_programming(X, y, variant="vanilla", **common)
    _, _, _, full_diag = genetic_programming(X, y, variant="full", **common)

    assert vanilla_diag["invalid_rate_after_pct"] > 0.0
    assert full_diag["invalid_rate_after_pct"] == 0.0
    assert full_diag["invalid_rate_after_pct"] < vanilla_diag["invalid_rate_after_pct"]


def test_unknown_variant_raises_value_error():
    X, y, _ = _make_i12_1_data(n=30)
    with pytest.raises(ValueError, match="Unknown variant"):
        genetic_programming(
            X, y, variant="nonexistent", population_size=6, generations=1
        )
