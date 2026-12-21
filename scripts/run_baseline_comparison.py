"""Compare all baseline adapters on one equation under a shared evaluation budget."""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.data_loader import load_problem

from src.vrc_gp.baselines import (
    FullVRCGPBaseline,
    GPLearnBaseline,
    ParsimonyPressureGPBaseline,
    PySRBaseline,
    StandardGPBaseline,
    run_benchmark,
)

DATASET = "I.14.4"
SEED = 42
SUBSET_SIZE = 500
MAX_EVALUATIONS = 1000
DIMENSIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "feynman"
    / "variable_dimensions_preview.json"
)
OUTPUT_CSV = PROJECT_ROOT / "results" / "baseline_comparison_I_14_4.csv"
OUTPUT_JSON = PROJECT_ROOT / "results" / "baseline_comparison_I_14_4.json"


def main():
    data = load_problem(DATASET, sigma=0.0, seed=SEED, benchmark="feynman")
    X_train, y_train = data["train"]
    X_val, y_val = data["validation"]
    X_test, y_test = data["test"]

    rng = np.random.default_rng(SEED)
    indices = np.sort(rng.choice(len(y_train), size=SUBSET_SIZE, replace=False))
    X_search = X_train[indices]
    y_search = y_train[indices]

    with open(DIMENSIONS_PATH, encoding="utf-8") as f:
        dim_entry = json.load(f)[DATASET]
    var_dims = [
        tuple(dim_entry["input_dimensions"][name])
        for name in dim_entry["input_variables"]
    ]

    methods = {
        "Standard GP": StandardGPBaseline(
            population_size=40,
            generations=25,
            max_depth=3,
            random_seed=SEED,
            variable_dimensions=var_dims,
        ),
        "Parsimony Pressure GP": ParsimonyPressureGPBaseline(
            population_size=40,
            generations=25,
            max_depth=3,
            random_seed=SEED,
            variable_dimensions=var_dims,
        ),
        "Full VRC-GP": FullVRCGPBaseline(
            population_size=40,
            generations=25,
            max_depth=3,
            random_seed=SEED,
            variable_dimensions=var_dims,
        ),
        "gplearn": GPLearnBaseline(
            population_size=40,
            generations=25,
            random_seed=SEED,
        ),
        "PySR": PySRBaseline(
            random_seed=SEED,
        ),
    }

    results = run_benchmark(
        methods=methods,
        X_train=X_search,
        y_train=y_search,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        max_evaluations=MAX_EVALUATIONS,
        output_csv=OUTPUT_CSV,
        output_json=OUTPUT_JSON,
    )

    print("\n" + "=" * 96)
    print(
        f"BASELINE COMPARISON: {DATASET} | train_subset={SUBSET_SIZE} | "
        f"shared budget={MAX_EVALUATIONS} evals | seed={SEED}"
    )
    print("=" * 96)
    print(
        f"{'Method':24s} | {'Status':11s} | {'Test RMSE':>10s} | {'Test NRMSE':>10s} | "
        f"{'Size':>4s} | {'Evals':>6s} | {'Dev%':>6s} | {'InBudget':>8s} | {'Time(s)':>7s}"
    )
    print("-" * 104)
    for row in results:
        t_rmse = f"{row['test_rmse']:.6f}" if row["test_rmse"] is not None else "-"
        t_nrmse = f"{row['test_nrmse']:.6f}" if row["test_nrmse"] is not None else "-"
        size = str(row["complexity"]) if row["complexity"] is not None else "-"
        evals = (
            str(row["total_evaluations"])
            if row["total_evaluations"] is not None
            else "-"
        )
        if row["total_evaluations"] is not None:
            dev = f"{(row['total_evaluations'] - MAX_EVALUATIONS) / MAX_EVALUATIONS * 100:+.1f}%"
        else:
            dev = "-"
        in_b = str(row["within_budget"]) if row["within_budget"] is not None else "-"
        rt = (
            f"{row['runtime_seconds']:.3f}"
            if row["runtime_seconds"] is not None
            else "-"
        )
        print(
            f"{row['method']:24s} | {row['status']:11s} | {t_rmse:>10s} | "
            f"{t_nrmse:>10s} | {size:>4s} | {evals:>6s} | {dev:>6s} | {in_b:>8s} | {rt:>7s}"
        )
        if row["status"] == "success":
            print(f"    expr: {row['expression']}")
        elif row["error"]:
            print(f"    note: {row['error']}")

    print(f"\nSaved CSV:  {OUTPUT_CSV}")
    print(f"Saved JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
