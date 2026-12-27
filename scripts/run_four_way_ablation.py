"""Four-way ablation study for VRC-GP.

Compares:
1. Vanilla GP
2. GP + Repair
3. GP + Complexity
4. Full VRC-GP

All methods use identical data subsets, seeds, and GP budgets.
Constant optimization is disabled to isolate repair and complexity.

Stage 4 additions:
- NMSE for training, validation, and test splits.
- Preserve existing RMSE, NRMSE, MAE, and R2 metrics.
- Preserve tree node count and all Stage 3 diagnostics.
- Save results to a separate Stage 4 CSV.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from configs.ablation_config import (
    COMMON_CONFIG,
    DATASETS,
    RANDOM_SEEDS,
    ABLATION_CONFIGS,
)
from src.vrc_gp.gp.algorithm import genetic_programming
from src.vrc_gp.expression import evaluate


DATA_DIR = PROJECT_ROOT / "data" / "splits" / "feynman"
OUTPUT_DIR = PROJECT_ROOT / "results"

TRAINING_SUBSET_SIZE = 2000
QUICK_TRAINING_SUBSET_SIZE = 500

FIELDS = [
    "dataset",
    "method",
    "seed",
    "runtime_seconds",
    "equation",
    "tree_size",
    "tree_depth",
    "search_rmse",
    "train_rmse",
    "train_nrmse",
    "train_nmse",
    "validation_rmse",
    "validation_nrmse",
    "validation_nmse",
    "test_rmse",
    "test_nrmse",
    "test_nmse",
    "test_mae",
    "test_r2",
    "generated_trees",
    "expressions_checked",
    "validation_checks_before",
    "validation_checks_after",
    "invalid_before_repair",
    "invalid_after_repair",
    "invalid_rate_before_pct",
    "invalid_rate_after_pct",
    "repaired_trees",
    "repair_success_rate_pct",
    "repair_calls",
    "changed_expressions",
    "total_repairs",
    "repair_types",
    "invalid_before_reasons",
    "invalid_after_reasons",
    "status",
    "error",
]


def load_split(dataset, split):
    """Load one prepared dataset split."""

    path = DATA_DIR / dataset / f"{split}.npz"

    with np.load(path) as data:
        X = np.asarray(data["X"], dtype=float)
        y = np.asarray(data["y"], dtype=float).reshape(-1)

    return X, y


def calculate_metrics(tree, X, y):
    """Calculate regression metrics for one split."""

    predictions = np.asarray(
        evaluate(tree, X),
        dtype=float,
    ).reshape(-1)

    y = np.asarray(y, dtype=float).reshape(-1)

    if predictions.shape != y.shape:
        raise ValueError(
            "Prediction and target shapes do not match."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Predictions contain NaN or infinity."
        )

    errors = predictions - y

    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))

    target_std = float(np.std(y))
    target_variance = float(np.var(y))

    nrmse = rmse / max(target_std, 1e-12)
    nmse = mse / max(target_variance, 1e-24)

    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else float("nan")
    )

    return {
        "rmse": rmse,
        "nrmse": nrmse,
        "nmse": nmse,
        "mae": mae,
        "r2": r2,
    }


def make_run_row(dataset, method, seed):
    """Create a row with safe defaults, including for failed runs."""

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "status": "failed",
        "error": "",
    }


def run_one_experiment(
    dataset,
    method,
    settings,
    seed,
    X_search,
    y_search,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    common_config,
):
    """Run one GP configuration and collect its results."""

    row = make_run_row(dataset, method, seed)
    start = time.perf_counter()

    try:
        tree, search_rmse, history, diagnostics = (
            genetic_programming(
                X_search,
                y_search,
                random_seed=seed,
                return_diagnostics=True,
                **common_config,
                **settings,
            )
        )

        runtime = time.perf_counter() - start

        train_metrics = calculate_metrics(
            tree, X_train, y_train
        )

        val_metrics = calculate_metrics(
            tree, X_val, y_val
        )

        test_metrics = calculate_metrics(
            tree, X_test, y_test
        )

        # -------------------------------------------------
        # Stage 3: Collect generated and validated trees.
        # -------------------------------------------------

        generated = diagnostics["generated_trees"]

        checked = diagnostics["expressions_checked"]

        checks_before = diagnostics[
            "validation_checks_before"
        ]

        checks_after = diagnostics[
            "validation_checks_after"
        ]

        invalid_before = diagnostics[
            "invalid_before_repair"
        ]

        invalid_after = diagnostics[
            "invalid_after_repair"
        ]

        invalid_rate_before = diagnostics[
            "invalid_rate_before_pct"
        ]

        invalid_rate_after = diagnostics[
            "invalid_rate_after_pct"
        ]

        repaired_trees = diagnostics["repaired_trees"]

        repair_stats = diagnostics["repair_stats"]

        row.update({
            "runtime_seconds": round(runtime, 6),
            "equation": str(tree),

            # Tree complexity
            "tree_size": tree.size(),
            "tree_depth": tree.depth(),

            "search_rmse": float(search_rmse),

            # Training metrics
            "train_rmse": train_metrics["rmse"],
            "train_nrmse": train_metrics["nrmse"],
            "train_nmse": train_metrics["nmse"],

            # Validation metrics
            "validation_rmse": val_metrics["rmse"],
            "validation_nrmse": val_metrics["nrmse"],
            "validation_nmse": val_metrics["nmse"],

            # Test metrics
            "test_rmse": test_metrics["rmse"],
            "test_nrmse": test_metrics["nrmse"],
            "test_nmse": test_metrics["nmse"],
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"],

            # Stage 3 tree diagnostics
            "generated_trees": generated,
            "expressions_checked": checked,
            "validation_checks_before": checks_before,
            "validation_checks_after": checks_after,

            "invalid_before_repair": invalid_before,
            "invalid_after_repair": invalid_after,

            "invalid_rate_before_pct": invalid_rate_before,
            "invalid_rate_after_pct": invalid_rate_after,

            "repaired_trees": repaired_trees,

            "repair_success_rate_pct": diagnostics[
                "repair_success_rate"
            ],

            # Repair statistics
            "repair_calls": repair_stats["total_calls"],

            "changed_expressions": repair_stats[
                "changed_expressions"
            ],

            "total_repairs": repair_stats["total_repairs"],

            "repair_types": json.dumps(
                repair_stats["repair_types"]
            ),

            # Invalid-expression reasons
            "invalid_before_reasons": json.dumps(
                diagnostics["invalid_before_reasons"]
            ),

            "invalid_after_reasons": json.dumps(
                diagnostics["invalid_after_reasons"]
            ),

            "status": "success",
            "error": "",
        })

        print(
            f"  Test NRMSE: {test_metrics['nrmse']:.6f}"
            f" | Test NMSE: {test_metrics['nmse']:.6f}"
            f" | Test RMSE: {test_metrics['rmse']:.6f}"
            f" | Size: {tree.size()}"
            f" | Generated: {generated}"
            f" | Invalid before/after: "
            f"{invalid_before}/{invalid_after}"
            f" | Repaired: {repaired_trees}"
            f" | Time: {runtime:.2f}s",
            flush=True,
        )

    except Exception as exc:
        row["runtime_seconds"] = round(
            time.perf_counter() - start, 6
        )

        row["error"] = repr(exc)

        print(
            f"  RUN FAILED: {exc}",
            flush=True,
        )

    return row


def main():
    parser = argparse.ArgumentParser(
        description="Run the four-way VRC-GP ablation study."
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small test on one dataset with two seeds.",
    )

    args = parser.parse_args()

    if args.quick:
        datasets = DATASETS[:1]
        seeds = [0, 1]
        training_subset_size = QUICK_TRAINING_SUBSET_SIZE

        common_config = {
            **COMMON_CONFIG,
            "population_size": 10,
            "generations": 3,
        }

        output_path = (
            OUTPUT_DIR / "four_way_ablation_stage4_quick.csv"
        )

    else:
        datasets = DATASETS
        seeds = RANDOM_SEEDS
        training_subset_size = TRAINING_SUBSET_SIZE

        common_config = dict(COMMON_CONFIG)

        output_path = (
            OUTPUT_DIR / "four_way_ablation_stage4.csv"
        )

    if common_config["constant_optimization_rate"] != 0.0:
        raise ValueError(
            "Constant optimization must remain disabled "
            "for this ablation experiment."
        )

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Move or rename it before starting another run."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_runs = (
        len(datasets)
        * len(seeds)
        * len(ABLATION_CONFIGS)
    )

    completed = 0
    failures = 0

    print("\n===== FOUR-WAY ABLATION STUDY =====")
    print(
        "Mode:",
        "QUICK TEST" if args.quick else "FULL EXPERIMENT",
    )
    print("Datasets:", datasets)
    print("Seeds:", seeds)
    print("Training subset size:", training_subset_size)
    print("Methods:", list(ABLATION_CONFIGS))
    print("Total runs:", total_runs)
    print("Output:", output_path)
    print("=" * 55, flush=True)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS,
        )

        writer.writeheader()
        file.flush()

        for dataset_index, dataset in enumerate(datasets):

            print(
                f"\n{'=' * 60}\n"
                f"DATASET: {dataset}\n"
                f"{'=' * 60}",
                flush=True,
            )

            X_train, y_train = load_split(dataset, "train")
            X_val, y_val = load_split(dataset, "validation")
            X_test, y_test = load_split(dataset, "test")

            if len(y_train) < training_subset_size:
                raise ValueError(
                    f"{dataset} has only {len(y_train)} "
                    f"training samples, fewer than the requested "
                    f"{training_subset_size}."
                )

            for seed in seeds:

                # Select one reproducible training subset.
                # All four methods receive exactly the same subset.
                subset_rng = np.random.default_rng(
                    np.random.SeedSequence([
                        seed,
                        dataset_index,
                    ])
                )

                indices = np.sort(
                    subset_rng.choice(
                        len(y_train),
                        size=training_subset_size,
                        replace=False,
                    )
                )

                X_search = X_train[indices]
                y_search = y_train[indices]

                for method, settings in ABLATION_CONFIGS.items():

                    completed += 1

                    print(
                        f"\n[{completed}/{total_runs}] "
                        f"{dataset} | {method} | seed={seed}",
                        flush=True,
                    )

                    row = run_one_experiment(
                        dataset=dataset,
                        method=method,
                        settings=settings,
                        seed=seed,
                        X_search=X_search,
                        y_search=y_search,
                        X_train=X_train,
                        y_train=y_train,
                        X_val=X_val,
                        y_val=y_val,
                        X_test=X_test,
                        y_test=y_test,
                        common_config=common_config,
                    )

                    if row["status"] != "success":
                        failures += 1

                    writer.writerow(row)
                    file.flush()

    print("\n===== ABLATION STUDY FINISHED =====")
    print("Total runs:", total_runs)
    print("Successful runs:", total_runs - failures)
    print("Failed runs:", failures)
    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()