"""Common benchmark runner for comparing symbolic regression baselines fairly."""

import csv
import json
from pathlib import Path

import numpy as np

from .base import SymbolicRegressionBaseline
from .resource_monitor import ProcessMemoryMonitor

RESULT_FIELDS = [
    "method",
    "status",
    "expression",
    "complexity",
    "node_count",
    "tree_depth",
    "runtime_seconds",
    "train_rmse",
    "train_nrmse",
    "validation_rmse",
    "validation_nrmse",
    "test_rmse",
    "test_nrmse",
    "test_mae",
    "test_r2",
    "function_evaluations",
    "gradient_evaluations",
    "total_evaluations",
    "evaluation_budget",
    "within_budget",
    "budget_exhausted",
    "invalid_rate_before_pct",
    "invalid_rate_after_pct",
    "mean_generation_time_seconds",
    "n_generations_logged",
    "peak_python_memory_mb",
    "peak_rss_memory_mb",
    "error",
]


def _compute_metrics(model: SymbolicRegressionBaseline, X, y):
    """Calculate regression metrics on a supplied dataset split."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    preds = np.asarray(model.predict(X), dtype=float).reshape(-1)

    if preds.shape != y.shape:
        raise ValueError("Prediction and target shapes do not match.")

    if not np.all(np.isfinite(preds)):
        raise ValueError("Predictions contain NaN or infinity.")

    errors = preds - y

    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    nrmse = rmse / max(float(np.std(y)), 1e-12)

    ss_res = float(np.sum(errors**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {
        "rmse": rmse,
        "nrmse": nrmse,
        "mae": mae,
        "r2": r2,
    }


def _extract_model_result(name, model, max_evaluations):
    """Extract common information from a fitted baseline."""

    if hasattr(model, "get_result"):
        base = dict(model.get_result())
    else:
        base = {
            "method": name,
            "expression": model.get_expression(),
            "complexity": model.get_complexity(),
            "depth": (model.get_depth() if hasattr(model, "get_depth") else None),
            "runtime_seconds": model.get_runtime(),
            "function_evaluations": None,
            "gradient_evaluations": None,
            "total_evaluations": None,
            "evaluation_budget": max_evaluations,
            "budget_exhausted": None,
            "invalid_rate_before_pct": None,
            "invalid_rate_after_pct": None,
            "mean_generation_time_seconds": None,
            "n_generations_logged": None,
            "peak_memory_mb": None,
            "status": "success",
            "error": "",
        }

    base["method"] = name
    base.setdefault("evaluation_budget", max_evaluations)

    return base


def evaluate_baseline(
    name: str,
    model: SymbolicRegressionBaseline,
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    X_test=None,
    y_test=None,
    max_evaluations=None,
):
    """Fit one baseline and collect metrics and resource information."""

    if not isinstance(model, SymbolicRegressionBaseline):
        raise TypeError(
            f"Baseline '{name}' must inherit from SymbolicRegressionBaseline."
        )

    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).reshape(-1)

    # Initialize exactly the fields declared in RESULT_FIELDS.
    row = {field: None for field in RESULT_FIELDS}

    row.update(
        {
            "method": name,
            "status": "failed",
            "evaluation_budget": max_evaluations,
            "error": "",
        }
    )

    # Monitor process and child-process RSS memory.
    memory_monitor = ProcessMemoryMonitor().start()

    try:
        # Apply the shared evaluation budget where supported.
        if max_evaluations is not None and hasattr(model, "max_evaluations"):
            model.max_evaluations = int(max_evaluations)

        # Only training data is passed to fit().
        model.fit(X_train, y_train)

        result = _extract_model_result(
            name,
            model,
            max_evaluations,
        )

        # Copy only fields declared in RESULT_FIELDS.
        # This prevents extra model-specific keys such as "depth"
        # and "peak_memory_mb" from appearing in the output.
        for field in RESULT_FIELDS:
            if field in result:
                row[field] = result[field]

        # Standardized structural metrics.
        row["complexity"] = result.get("complexity")
        row["node_count"] = result.get(
            "node_count",
            result.get("complexity"),
        )
        row["tree_depth"] = result.get(
            "tree_depth",
            result.get("depth"),
        )

        # Validity diagnostics.
        row["invalid_rate_before_pct"] = result.get("invalid_rate_before_pct")
        row["invalid_rate_after_pct"] = result.get("invalid_rate_after_pct")

        # Generation-level diagnostics.
        row["mean_generation_time_seconds"] = result.get("mean_generation_time_seconds")
        row["n_generations_logged"] = result.get("n_generations_logged")

        # Python memory measured using tracemalloc.
        row["peak_python_memory_mb"] = result.get(
            "peak_python_memory_mb",
            result.get("peak_memory_mb"),
        )

        # Training metrics.
        train_m = _compute_metrics(
            model,
            X_train,
            y_train,
        )

        row["train_rmse"] = train_m["rmse"]
        row["train_nrmse"] = train_m["nrmse"]

        # Validation metrics.
        if X_val is not None and y_val is not None:
            val_m = _compute_metrics(
                model,
                X_val,
                y_val,
            )

            row["validation_rmse"] = val_m["rmse"]
            row["validation_nrmse"] = val_m["nrmse"]

        # Test metrics.
        if X_test is not None and y_test is not None:
            test_m = _compute_metrics(
                model,
                X_test,
                y_test,
            )

            row["test_rmse"] = test_m["rmse"]
            row["test_nrmse"] = test_m["nrmse"]
            row["test_mae"] = test_m["mae"]
            row["test_r2"] = test_m["r2"]

        # Evaluation budget check.
        total_evals = row["total_evaluations"]

        if max_evaluations is not None and total_evals is not None:
            row["within_budget"] = bool(total_evals <= max_evaluations)
        else:
            row["within_budget"] = None

        row["status"] = "success"
        row["error"] = ""

    except ImportError as exc:
        row["status"] = "unavailable"
        row["error"] = repr(exc)

    except Exception as exc:
        row["status"] = "failed"
        row["error"] = repr(exc)

    finally:
        # Always stop the monitor, even if fitting fails.
        row["peak_rss_memory_mb"] = memory_monitor.stop()

    # Final schema guarantee: preserve exact field names and order.
    return {field: row.get(field) for field in RESULT_FIELDS}


def run_benchmark(
    methods: dict[str, SymbolicRegressionBaseline],
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    X_test=None,
    y_test=None,
    max_evaluations=None,
    output_csv=None,
    output_json=None,
):
    """Run all baselines on identical data with a shared budget."""

    # Copy arrays so every method receives identical inputs.
    X_train_fixed = np.array(
        X_train,
        dtype=float,
        copy=True,
    )

    y_train_fixed = np.array(
        y_train,
        dtype=float,
        copy=True,
    ).reshape(-1)

    X_val_fixed = None if X_val is None else np.array(X_val, dtype=float, copy=True)

    y_val_fixed = (
        None if y_val is None else np.array(y_val, dtype=float, copy=True).reshape(-1)
    )

    X_test_fixed = None if X_test is None else np.array(X_test, dtype=float, copy=True)

    y_test_fixed = (
        None if y_test is None else np.array(y_test, dtype=float, copy=True).reshape(-1)
    )

    results = []

    for name, model in methods.items():
        row = evaluate_baseline(
            name=name,
            model=model,
            X_train=X_train_fixed,
            y_train=y_train_fixed,
            X_val=X_val_fixed,
            y_val=y_val_fixed,
            X_test=X_test_fixed,
            y_test=y_test_fixed,
            max_evaluations=max_evaluations,
        )

        results.append(row)

    # Save CSV results.
    if output_csv is not None:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=RESULT_FIELDS,
            )

            writer.writeheader()
            writer.writerows(results)

    # Save JSON results.
    if output_json is not None:
        json_path = Path(output_json)
        json_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with json_path.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                {
                    "evaluation_budget": max_evaluations,
                    "training_samples": len(y_train_fixed),
                    "n_features": int(X_train_fixed.shape[1]),
                    "results": results,
                },
                f,
                indent=2,
                allow_nan=True,
            )

    return results
