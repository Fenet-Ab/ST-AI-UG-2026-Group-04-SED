
"""Repeated noise-robustness benchmark for Standard GP and Full VRC-GP."""

import csv
import time
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.gp.algorithm import genetic_programming
from src.vrc_gp.expression import evaluate


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BASE = PROJECT_ROOT / "data" / "splits" / "feynman"

# Preserve the original failed CSV.
OUTPUT = PROJECT_ROOT / "results" / "noise_feynman_repeated_v2.csv"

DATASETS = [
    "I.12.1",
    "I.14.3",
    "I.14.4",
    "I.39.1",
    "II.3.24",
    "II.38.14",
]

SEEDS = [7, 21, 42]

NOISE_LEVELS = [0.01, 0.05, 0.10]

SEARCH_SUBSET_SIZE = 2000

COMMON = {
    "population_size": 40,
    "generations": 20,
    "max_depth": 3,
    "crossover_rate": 0.8,
    "mutation_rate": 0.2,
    "tournament_size": 3,
    "constant_optimization_iterations": 25,
}

METHODS = {
    "Standard GP": {
        "use_repair": False,
        "complexity_weight": 0.0,
        "constant_optimization_rate": 0.0,
    },
    "Full VRC-GP": {
        "use_repair": True,
        "complexity_weight": 0.01,
        "constant_optimization_rate": 0.1,
    },
}

FIELDS = [
    "dataset",
    "method",
    "seed",
    "noise_level",
    "noise_std",
    "runtime_seconds",
    "equation",
    "tree_size",
    "tree_depth",
    "search_rmse_noisy",
    "train_rmse_clean",
    "train_nrmse_clean",
    "validation_rmse_clean",
    "validation_nrmse_clean",
    "test_rmse_clean",
    "test_nrmse_clean",
    "test_mae_clean",
    "test_r2_clean",
    "status",
    "error",
]


# ---------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------

def calculate_metrics(y_true, y_pred):
    """Calculate regression metrics using the supplied targets."""

    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "Prediction and target shapes do not match."
        )

    if not np.all(np.isfinite(y_pred)):
        raise ValueError(
            "Predictions contain non-finite values."
        )

    errors = y_true - y_pred

    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))

    target_std = float(np.std(y_true))
    nrmse = rmse / max(target_std, 1e-12)

    ss_res = float(np.sum(errors ** 2))
    ss_total = float(
        np.sum((y_true - np.mean(y_true)) ** 2)
    )

    if ss_total < 1e-12:
        r2 = float("nan")
    else:
        r2 = float(1.0 - ss_res / ss_total)

    return {
        "rmse": rmse,
        "nrmse": nrmse,
        "mae": mae,
        "r2": r2,
    }


# ---------------------------------------------------------
# Load dataset
# ---------------------------------------------------------

def load_dataset(dataset_name):
    """Load train, validation, and test splits."""

    dataset_dir = BASE / dataset_name

    train = np.load(dataset_dir / "train.npz")
    validation = np.load(dataset_dir / "validation.npz")
    test = np.load(dataset_dir / "test.npz")

    return {
        "train": (
            np.asarray(train["X"], dtype=float),
            np.asarray(train["y"], dtype=float).reshape(-1),
        ),
        "validation": (
            np.asarray(validation["X"], dtype=float),
            np.asarray(validation["y"], dtype=float).reshape(-1),
        ),
        "test": (
            np.asarray(test["X"], dtype=float),
            np.asarray(test["y"], dtype=float).reshape(-1),
        ),
    }


# ---------------------------------------------------------
# Run one experiment
# ---------------------------------------------------------

def run_experiment(
    dataset_name,
    method_name,
    seed,
    noise_level,
    splits,
    X_search_clean,
    y_search_clean,
    noisy_targets,
):
    """Run one GP experiment and evaluate against clean targets."""

    settings = METHODS[method_name]

    X_train, y_train = splits["train"]
    X_validation, y_validation = splits["validation"]
    X_test, y_test = splits["test"]

    start_time = time.perf_counter()

    try:
        # Discover an expression using noisy training targets.
        best_tree, search_rmse, history = genetic_programming(
            X_search_clean,
            noisy_targets,
            random_seed=seed,
            **COMMON,
            **settings,
        )

        runtime = time.perf_counter() - start_time

        # Evaluate using the project's actual evaluate() function.
        # All evaluation targets are clean.
        train_predictions = evaluate(
            best_tree,
            X_train,
        )

        validation_predictions = evaluate(
            best_tree,
            X_validation,
        )

        test_predictions = evaluate(
            best_tree,
            X_test,
        )

        train_metrics = calculate_metrics(
            y_train,
            train_predictions,
        )

        validation_metrics = calculate_metrics(
            y_validation,
            validation_predictions,
        )

        test_metrics = calculate_metrics(
            y_test,
            test_predictions,
        )

        result = {
            "dataset": dataset_name,
            "method": method_name,
            "seed": seed,
            "noise_level": noise_level,
            "noise_std": float(
                noise_level * np.std(y_search_clean)
            ),
            "runtime_seconds": runtime,
            "equation": best_tree.to_string(),
            "tree_size": best_tree.size(),
            "tree_depth": best_tree.depth(),
            "search_rmse_noisy": float(search_rmse),
            "train_rmse_clean": train_metrics["rmse"],
            "train_nrmse_clean": train_metrics["nrmse"],
            "validation_rmse_clean": validation_metrics["rmse"],
            "validation_nrmse_clean": validation_metrics["nrmse"],
            "test_rmse_clean": test_metrics["rmse"],
            "test_nrmse_clean": test_metrics["nrmse"],
            "test_mae_clean": test_metrics["mae"],
            "test_r2_clean": test_metrics["r2"],
            "status": "success",
            "error": "",
        }

        print(
            f"SUCCESS | {dataset_name} | {method_name} | "
            f"seed={seed} | noise={noise_level:.0%} | "
            f"test NRMSE={test_metrics['nrmse']:.6f} | "
            f"time={runtime:.2f}s",
            flush=True,
        )

        return result

    except Exception as exc:

        runtime = time.perf_counter() - start_time

        print(
            f"FAILED | {dataset_name} | {method_name} | "
            f"seed={seed} | noise={noise_level:.0%} | "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        return {
            "dataset": dataset_name,
            "method": method_name,
            "seed": seed,
            "noise_level": noise_level,
            "noise_std": float(
                noise_level * np.std(y_search_clean)
            ),
            "runtime_seconds": runtime,
            "equation": "",
            "tree_size": "",
            "tree_depth": "",
            "search_rmse_noisy": "",
            "train_rmse_clean": "",
            "train_nrmse_clean": "",
            "validation_rmse_clean": "",
            "validation_nrmse_clean": "",
            "test_rmse_clean": "",
            "test_nrmse_clean": "",
            "test_mae_clean": "",
            "test_r2_clean": "",
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------

def main():

    if not BASE.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {BASE}"
        )

    for dataset_name in DATASETS:
        if not (BASE / dataset_name).is_dir():
            raise FileNotFoundError(
                f"Missing dataset directory: {BASE / dataset_name}"
            )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output file already exists: {OUTPUT}\n"
            "Rename or move the existing file before running again."
        )

    total_runs = (
        len(DATASETS)
        * len(SEEDS)
        * len(NOISE_LEVELS)
        * len(METHODS)
    )

    completed = 0
    successful = 0
    failed = 0

    print("=" * 70)
    print("NOISE ROBUSTNESS BENCHMARK")
    print("=" * 70)
    print(f"Datasets: {len(DATASETS)}")
    print(f"Seeds: {SEEDS}")
    print(f"Noise levels: {NOISE_LEVELS}")
    print(f"Methods: {list(METHODS.keys())}")
    print(f"Training subset size: {SEARCH_SUBSET_SIZE}")
    print(f"Total experiments: {total_runs}")
    print(f"Output: {OUTPUT}")
    print("=" * 70, flush=True)

    with open(
        OUTPUT,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=FIELDS,
        )

        writer.writeheader()
        csv_file.flush()

        for dataset_index, dataset_name in enumerate(DATASETS):

            print(
                f"\n{'=' * 70}\n"
                f"DATASET: {dataset_name}\n"
                f"{'=' * 70}",
                flush=True,
            )

            splits = load_dataset(dataset_name)

            X_train, y_train = splits["train"]

            for seed in SEEDS:

                # Select one fixed training subset per dataset/seed.
                # Both methods and all noise levels use this subset.
                rng = np.random.default_rng(seed)

                subset_size = min(
                    SEARCH_SUBSET_SIZE,
                    len(y_train),
                )

                indices = rng.choice(
                    len(y_train),
                    size=subset_size,
                    replace=False,
                )

                X_search_clean = X_train[indices]
                y_search_clean = y_train[indices]

                for noise_index, noise_level in enumerate(
                    NOISE_LEVELS
                ):

                    # Generate one shared noisy target array.
                    # Standard GP and Full VRC-GP get identical noise.
                    noise_rng = np.random.default_rng(
                        np.random.SeedSequence(
                            [seed, dataset_index, noise_index]
                        )
                    )

                    noise_std = (
                        noise_level * np.std(y_search_clean)
                    )

                    noise = noise_rng.normal(
                        loc=0.0,
                        scale=noise_std,
                        size=y_search_clean.shape,
                    )

                    noisy_targets = y_search_clean + noise

                    print(
                        f"\nDataset={dataset_name}, "
                        f"seed={seed}, "
                        f"noise={noise_level:.0%}, "
                        f"noise std={noise_std:.6f}",
                        flush=True,
                    )

                    for method_name in METHODS:

                        result = run_experiment(
                            dataset_name=dataset_name,
                            method_name=method_name,
                            seed=seed,
                            noise_level=noise_level,
                            splits=splits,
                            X_search_clean=X_search_clean,
                            y_search_clean=y_search_clean,
                            noisy_targets=noisy_targets,
                        )

                        writer.writerow(result)
                        csv_file.flush()

                        completed += 1

                        if result["status"] == "success":
                            successful += 1
                        else:
                            failed += 1

                        print(
                            f"Progress: {completed}/{total_runs} | "
                            f"Success: {successful} | Failed: {failed}",
                            flush=True,
                        )

    print("\n" + "=" * 70)
    print("NOISE BENCHMARK FINISHED")
    print("=" * 70)
    print(f"Completed experiments: {completed}")
    print(f"Successful experiments: {successful}")
    print(f"Failed experiments: {failed}")
    print(f"Expected experiments: {total_runs}")
    print(f"Results saved to: {OUTPUT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
