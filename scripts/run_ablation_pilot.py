"""Step 5 pilot ablation benchmark: 4 variants x 3 equations x 3 seeds.

Variants:
  (a) vanilla         - no repair, no complexity penalty
  (b) repair_only     - repair enabled, no complexity penalty
  (c) complexity_only - no repair, MDL/BIC complexity penalty
  (d) full            - repair enabled, MDL/BIC complexity penalty (Full VRC-GP)

All four variants share identical training subsets, seeds, GP budgets,
variable dimensions, and L-BFGS-B constant optimization (max 15 iterations).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.data_loader import load_problem

from configs.ablation_config import ABLATION_VARIANTS
from src.vrc_gp.expression import evaluate
from src.vrc_gp.gp.algorithm import genetic_programming

DIMENSIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "feynman"
    / "variable_dimensions_preview.json"
)
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "results" / "ablation_pilot_step5.csv"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "results" / "ablation_pilot_step5_summary.json"

DEFAULT_DATASETS = ["I.12.1", "I.14.3", "II.38.14"]
DEFAULT_SEEDS = [7, 21, 42]
SEARCH_SUBSET_SIZE = 500

COMMON_GP_CONFIG = {
    "population_size": 30,
    "generations": 15,
    "max_depth": 3,
    "crossover_rate": 0.8,
    "mutation_rate": 0.2,
    "tournament_size": 3,
    "constant_optimization_method": "l-bfgs-b",
    "constant_optimization_rate": 0.2,
    "constant_optimization_iterations": 15,
}

FIELDS = [
    "dataset",
    "variant",
    "label",
    "use_repair",
    "use_complexity",
    "complexity_metric",
    "seed",
    "runtime_seconds",
    "equation",
    "tree_size",
    "tree_depth",
    "search_rmse",
    "train_rmse",
    "train_nrmse",
    "validation_rmse",
    "validation_nrmse",
    "test_rmse",
    "test_nrmse",
    "test_r2",
    "invalid_before_repair",
    "repaired_trees",
    "invalid_after_repair",
    "invalid_rate_before_pct",
    "invalid_rate_after_pct",
    "repair_success_rate",
    "function_evaluations",
    "gradient_evaluations",
    "total_evaluations",
    "optimization_calls",
    "status",
    "error",
]


def load_variable_dimensions(dataset, dim_data):
    entry = dim_data[dataset]
    return [tuple(entry["input_dimensions"][name]) for name in entry["input_variables"]]


def compute_metrics(tree, X, y):
    preds = np.asarray(evaluate(tree, X), dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if not np.all(np.isfinite(preds)):
        raise ValueError("Non-finite predictions encountered.")
    errors = preds - y
    rmse = float(np.sqrt(np.mean(errors**2)))
    nrmse = rmse / max(float(np.std(y)), 1e-12)
    ss_res = float(np.sum(errors**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "nrmse": nrmse, "r2": r2}


def main():
    parser = argparse.ArgumentParser(
        description="Run the Step 5 VRC-GP ablation pilot."
    )
    parser.add_argument(
        "--variant",
        default="all",
        choices=list(ABLATION_VARIANTS.keys()) + ["all"],
        help="Run a single ablation variant or all four.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="Feynman dataset IDs for the pilot.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Random seeds for the pilot.",
    )
    parser.add_argument(
        "--output-csv",
        default=str(DEFAULT_OUTPUT_CSV),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--output-json",
        default=str(DEFAULT_OUTPUT_JSON),
        help="Output summary JSON path.",
    )
    args = parser.parse_args()

    selected_variants = (
        list(ABLATION_VARIANTS.keys()) if args.variant == "all" else [args.variant]
    )

    with open(DIMENSIONS_PATH, encoding="utf-8") as f:
        dim_data = json.load(f)

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    total_runs = len(args.datasets) * len(args.seeds) * len(selected_variants)
    run_idx = 0

    for dataset_idx, dataset in enumerate(args.datasets):
        data = load_problem(dataset, sigma=0.0, seed=42, benchmark="feynman")
        X_train, y_train = data["train"]
        X_val, y_val = data["validation"]
        X_test, y_test = data["test"]
        var_dims = load_variable_dimensions(dataset, dim_data)

        for seed in args.seeds:
            # Identical training subset for all four variants on (dataset, seed).
            rng = np.random.default_rng(np.random.SeedSequence([seed, dataset_idx]))
            indices = np.sort(
                rng.choice(len(y_train), size=SEARCH_SUBSET_SIZE, replace=False)
            )
            X_search = X_train[indices]
            y_search = y_train[indices]

            for variant_key in selected_variants:
                preset = ABLATION_VARIANTS[variant_key]
                run_idx += 1
                print(
                    f"[{run_idx}/{total_runs}] {dataset} | {preset['label']} | seed={seed}",
                    flush=True,
                )

                row = {
                    "dataset": dataset,
                    "variant": variant_key,
                    "label": preset["label"],
                    "use_repair": preset["use_repair"],
                    "use_complexity": preset["use_complexity"],
                    "complexity_metric": preset["complexity_metric"],
                    "seed": seed,
                    "status": "failed",
                    "error": "",
                }

                start = time.perf_counter()
                try:
                    best_tree, search_rmse, history, diag = genetic_programming(
                        X_search,
                        y_search,
                        random_seed=seed,
                        variant=variant_key,
                        variable_dimensions=var_dims,
                        return_diagnostics=True,
                        **COMMON_GP_CONFIG,
                    )
                    runtime = time.perf_counter() - start

                    train_m = compute_metrics(best_tree, X_train, y_train)
                    val_m = compute_metrics(best_tree, X_val, y_val)
                    test_m = compute_metrics(best_tree, X_test, y_test)

                    row.update(
                        {
                            "runtime_seconds": round(runtime, 4),
                            "equation": best_tree.to_string(),
                            "tree_size": best_tree.size(),
                            "tree_depth": best_tree.depth(),
                            "search_rmse": float(search_rmse),
                            "train_rmse": train_m["rmse"],
                            "train_nrmse": train_m["nrmse"],
                            "validation_rmse": val_m["rmse"],
                            "validation_nrmse": val_m["nrmse"],
                            "test_rmse": test_m["rmse"],
                            "test_nrmse": test_m["nrmse"],
                            "test_r2": test_m["r2"],
                            "invalid_before_repair": diag["invalid_before_repair"],
                            "repaired_trees": diag["repaired_trees"],
                            "invalid_after_repair": diag["invalid_after_repair"],
                            "invalid_rate_before_pct": round(
                                diag["invalid_rate_before_pct"], 4
                            ),
                            "invalid_rate_after_pct": round(
                                diag["invalid_rate_after_pct"], 4
                            ),
                            "repair_success_rate": diag["repair_success_rate"],
                            "function_evaluations": diag["function_evaluations"],
                            "gradient_evaluations": diag["gradient_evaluations"],
                            "total_evaluations": diag["total_evaluations"],
                            "optimization_calls": diag["optimization_calls"],
                            "status": "success",
                        }
                    )
                except Exception as exc:
                    row["runtime_seconds"] = round(time.perf_counter() - start, 4)
                    row["error"] = repr(exc)

                rows.append(row)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for variant_key in selected_variants:
        v_rows = [
            r for r in rows if r["variant"] == variant_key and r["status"] == "success"
        ]
        if not v_rows:
            continue
        repair_rates = [
            r["repair_success_rate"]
            for r in v_rows
            if r["repair_success_rate"] is not None
        ]
        summary[variant_key] = {
            "label": ABLATION_VARIANTS[variant_key]["label"],
            "runs": len(v_rows),
            "mean_test_rmse": float(np.mean([r["test_rmse"] for r in v_rows])),
            "mean_test_nrmse": float(np.mean([r["test_nrmse"] for r in v_rows])),
            "mean_test_r2": float(np.mean([r["test_r2"] for r in v_rows])),
            "mean_tree_size": float(np.mean([r["tree_size"] for r in v_rows])),
            "mean_invalid_rate_before_pct": float(
                np.mean([r["invalid_rate_before_pct"] for r in v_rows])
            ),
            "mean_invalid_rate_after_pct": float(
                np.mean([r["invalid_rate_after_pct"] for r in v_rows])
            ),
            "mean_repair_success_rate_pct": (
                float(np.mean(repair_rates)) if repair_rates else None
            ),
            "mean_total_evaluations": float(
                np.mean([r["total_evaluations"] for r in v_rows])
            ),
            "mean_runtime_seconds": float(
                np.mean([r["runtime_seconds"] for r in v_rows])
            ),
        }

    check_passed = None
    if "vanilla" in summary and "full" in summary:
        check_passed = (
            summary["full"]["mean_invalid_rate_after_pct"]
            < summary["vanilla"]["mean_invalid_rate_after_pct"]
        )

    payload = {
        "datasets": args.datasets,
        "seeds": args.seeds,
        "search_subset_size": SEARCH_SUBSET_SIZE,
        "gp_config": COMMON_GP_CONFIG,
        "summary_by_variant": summary,
        "full_lower_invalid_rate_than_vanilla": check_passed,
    }
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 92)
    print("STEP 5 ABLATION PILOT SUMMARY")
    print("=" * 92)
    print(
        f"{'Variant':38s} | {'Runs':>4s} | {'NRMSE':>8s} | {'Size':>5s} | "
        f"{'InvBef%':>7s} | {'InvAft%':>7s} | {'Evals':>7s} | {'Time(s)':>7s}"
    )
    print("-" * 92)
    for variant_key in selected_variants:
        if variant_key not in summary:
            continue
        s = summary[variant_key]
        print(
            f"{s['label']:38s} | {s['runs']:4d} | {s['mean_test_nrmse']:8.4f} | "
            f"{s['mean_tree_size']:5.2f} | {s['mean_invalid_rate_before_pct']:7.2f} | "
            f"{s['mean_invalid_rate_after_pct']:7.2f} | {s['mean_total_evaluations']:7.1f} | "
            f"{s['mean_runtime_seconds']:7.2f}"
        )

    failed = [r for r in rows if r["status"] != "success"]
    print(f"\nSuccessful runs: {len(rows) - len(failed)} / {len(rows)}")
    if check_passed is not None:
        print(
            f"Check: (d) full invalid_rate_after_pct "
            f"({summary['full']['mean_invalid_rate_after_pct']:.2f}%) < "
            f"(a) vanilla ({summary['vanilla']['mean_invalid_rate_after_pct']:.2f}%): "
            f"{check_passed}"
        )
    print(f"Saved CSV:  {output_csv}")
    print(f"Saved JSON: {output_json}")

    if failed or check_passed is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
