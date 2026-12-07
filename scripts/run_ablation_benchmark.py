
"""Noise robustness benchmark for Standard GP and Full VRC-GP."""

import csv
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.vrc_gp.gp.algorithm import genetic_programming
from src.vrc_gp.expression import evaluate


BASE = PROJECT_ROOT / "data" / "splits" / "feynman"
OUTPUT = PROJECT_ROOT / "results" / "noise_feynman_repeated.csv"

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

TRAINING_SUBSET_SIZE = 2000

COMMON = {
    "population_size": 40,
    "generations": 20,
    "max_depth": 3,
    "crossover_rate": 0.8,
    "mutation_rate": 0.2,
    "tournament_size": 3,
    "constant_optimization_iterations": 25,
}

CONFIGURATIONS = {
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


def calculate_metrics(tree, X, y):
    """Calculate metrics against the supplied targets."""

    predictions = np.asarray(
        evaluate(tree, X), dtype=float
    ).reshape(-1)

    if predictions.shape != y.shape:
        raise ValueError(
            "Prediction and target shapes do not match."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Predictions contain NaN or infinity."
        )

    errors = predictions - y

    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))

    target_std = float(np.std(y))
    nrmse = rmse / max(target_std, 1e-12)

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
        "mae": mae,
        "r2": r2,
    }


def load_split(dataset, split):
    """Load one dataset split."""

    data = np.load(
        BASE / dataset / f"{split}.npz"
    )

    return (
        np.asarray(data["X"], dtype=float),
        np.asarray(data["y"], dtype=float).reshape(-1),
    )


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Rename or move it "
            "before starting a new experiment."
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_runs = (
        len(DATASETS)
        * len(SEEDS)
        * len(NOISE_LEVELS)
        * len(CONFIGURATIONS)
    )

    completed = 0
    failures = 0

    with OUTPUT.open(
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

        for dataset_index, dataset in enumerate(DATASETS):

            print(
                f"\n{'=' * 65}\n"
                f"DATASET: {dataset}\n"
                f"{'=' * 65}",
                flush=True,
            )

            X_train, y_train = load_split(
                dataset, "train"
            )

            X_val, y_val = load_split(
                dataset, "validation"
            )

            X_test, y_test = load_split(
                dataset, "test"
            )

            if len(y_train) < TRAINING_SUBSET_SIZE:
                raise ValueError(
                    f"{dataset} has fewer than "
                    f"{TRAINING_SUBSET_SIZE} training samples."
                )

            for seed in SEEDS:

                # Select the same training subset for both methods
                # and every noise level for this dataset and seed.
                subset_rng = np.random.default_rng(seed)

                indices = np.sort(
                    subset_rng.choice(
                        len(y_train),
                        size=TRAINING_SUBSET_SIZE,
                        replace=False,
                    )
                )

                X_search = X_train[indices]
                y_search_clean = y_train[indices]

                clean_target_std = float(
                    np.std(y_search_clean)
                )

                for noise_index, noise_level in enumerate(
                    NOISE_LEVELS
                ):

                    # Generate one reproducible noisy target array.
                    # Both methods receive exactly the same noise.
                    noise_rng = np.random.default_rng(
                        np.random.SeedSequence([
                            seed,
                            dataset_index,
                            noise_index,
                        ])
                    )

                    noise_std = (
                        noise_level * clean_target_std
                    )

                    noise = noise_rng.normal(
                        loc=0.0,
                        scale=noise_std,
                        size=y_search_clean.shape,
                    )

                    y_search_noisy = (
                        y_search_clean + noise
                    )

                    for method, settings in CONFIGURATIONS.items():

                        completed += 1

                        print(
                            f"\n[{completed}/{total_runs}] "
                            f"{dataset} | {method} | "
                            f"seed={seed} | "
                            f"noise={noise_level:.0%}",
                            flush=True,
                        )

                        row = {
                            "dataset": dataset,
                            "method": method,
                            "seed": seed,
                            "noise_level": noise_level,
                            "noise_std": noise_std,
                            "status": "failed",
                            "error": "",
                        }

                        start = time.perf_counter()

                        try:

                            tree, search_rmse, history = (
                                genetic_programming(
                                    X_search,
                                    y_search_noisy,
                                    random_seed=seed,
                                    **COMMON,
                                    **settings,
                                )
                            )

                            runtime = (
                                time.perf_counter() - start
                            )

                            # All evaluation targets remain clean.
                            train_metrics = calculate_metrics(
                                tree,
                                X_train,
                                y_train,
                            )

                            val_metrics = calculate_metrics(
                                tree,
                                X_val,
                                y_val,
                            )

                            test_metrics = calculate_metrics(
                                tree,
                                X_test,
                                y_test,
                            )

                            row.update({
                                "runtime_seconds": round(
                                    runtime, 6
                                ),
                                "equation": str(tree),
                                "tree_size": tree.size(),
                                "tree_depth": tree.depth(),
                                "search_rmse_noisy": float(
                                    search_rmse
                                ),
                                "status": "success",
                            })

                            for split, metrics in [
                                ("train", train_metrics),
                                ("validation", val_metrics),
                                ("test", test_metrics),
                            ]:

                                for metric, value in metrics.items():

                                    if split == "train":
                                        key = (
                                            f"train_{metric}_clean"
                                        )
                                    elif split == "validation":
                                        key = (
                                            f"validation_{metric}_clean"
                                        )
                                    else:
                                        key = (
                                            f"test_{metric}_clean"
                                        )

                                    if key in FIELDS:
                                        row[key] = value

                            print(
                                f"Clean test NRMSE="
                                f"{test_metrics['nrmse']:.6f} | "
                                f"Clean test RMSE="
                                f"{test_metrics['rmse']:.6f} | "
                                f"Size={tree.size()} | "
                                f"Time={runtime:.2f}s",
                                flush=True,
                            )

                        except Exception as exc:

                            failures += 1

                            row["runtime_seconds"] = (
                                time.perf_counter() - start
                            )

                            row["error"] = repr(exc)

                            print(
                                f"RUN FAILED: {exc}",
                                flush=True,
                            )

                        writer.writerow(row)
                        file.flush()

    print("\n===== NOISE BENCHMARK FINISHED =====")
    print("Total runs:", total_runs)
    print("Failures:", failures)
    print("Successful runs:", total_runs - failures)
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
