"""Validation-only hyperparameter selection for Full VRC-GP.

Strictly never reads or evaluates the test split.
Uses identical training subsets, 7D SI dimension metadata, 5 seeds,
and a shared 1,000-evaluation budget across all candidate configs.
"""

import contextlib
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.data_loader import load_problem

from src.vrc_gp.expression import evaluate
from src.vrc_gp.gp.algorithm import genetic_programming

DIMENSIONS_DIR = PROJECT_ROOT / "data" / "evaluation"
OUTPUT_CSV = PROJECT_ROOT / "results" / "validation_config_selection.csv"
OUTPUT_JSON = PROJECT_ROOT / "results" / "validation_config_selection.json"

EQUATIONS = [
    ("feynman", "I.10.7"),
    ("feynman", "I.12.1"),
    ("feynman", "I.14.4"),
    ("nguyen", "Nguyen-1"),
    ("nguyen", "Nguyen-5"),
    ("nguyen", "Nguyen-8"),
]
SEEDS = [7, 21, 42, 100, 202]
SUBSET_SIZE = 500
BUDGET = 1000

CANDIDATE_CONFIGS = {
    "random_opt_p30_r0.05_it5": {
        "population_size": 30,
        "generations": 50,
        "max_depth": 5,
        "constant_optimization_rate": 0.05,
        "constant_optimization_iterations": 5,
        "optimize_elites_only": False,
        "complexity_metric": "mdl_bic",
    },
    "elite_opt_p30_it5": {
        "population_size": 30,
        "generations": 50,
        "max_depth": 5,
        "constant_optimization_rate": 1.0,
        "constant_optimization_iterations": 5,
        "optimize_elites_only": True,
        "complexity_metric": "mdl_bic",
    },
    "elite_opt_p30_it15": {
        "population_size": 30,
        "generations": 50,
        "max_depth": 5,
        "constant_optimization_rate": 1.0,
        "constant_optimization_iterations": 15,
        "optimize_elites_only": True,
        "complexity_metric": "mdl_bic",
    },
    "elite_opt_p25_it8": {
        "population_size": 25,
        "generations": 50,
        "max_depth": 5,
        "constant_optimization_rate": 1.0,
        "constant_optimization_iterations": 8,
        "optimize_elites_only": True,
        "complexity_metric": "mdl_bic",
    },
    "elite_opt_p40_it5": {
        "population_size": 40,
        "generations": 50,
        "max_depth": 5,
        "constant_optimization_rate": 1.0,
        "constant_optimization_iterations": 5,
        "optimize_elites_only": True,
        "complexity_metric": "mdl_bic",
    },
    "no_opt_p30": {
        "population_size": 30,
        "generations": 50,
        "max_depth": 5,
        "constant_optimization_rate": 0.0,
        "constant_optimization_iterations": 5,
        "optimize_elites_only": False,
        "complexity_metric": "mdl_bic",
    },
}


def load_var_dims(benchmark, equation):
    path = DIMENSIONS_DIR / benchmark / "variable_dimensions_preview.json"
    with path.open(encoding="utf-8") as f:
        entry = json.load(f)[equation]
    return [
        tuple(float(v) for v in entry["input_dimensions"][name])
        for name in entry["input_variables"]
    ]


def main():
    rows = []
    # Preload data (train + validation ONLY — never touch test split!).
    datasets = {}
    for benchmark, equation in EQUATIONS:
        data = load_problem(equation, sigma=0.0, seed=42, benchmark=benchmark)
        X_train, y_train = data["train"]
        X_val, y_val = data["validation"]
        var_dims = load_var_dims(benchmark, equation)
        datasets[(benchmark, equation)] = (X_train, y_train, X_val, y_val, var_dims)

    for config_name, cfg in CANDIDATE_CONFIGS.items():
        for (benchmark, equation), (
            X_train,
            y_train,
            X_val,
            y_val,
            var_dims,
        ) in datasets.items():
            val_std = max(float(np.std(y_val)), 1e-12)
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                idx = np.sort(rng.choice(len(y_train), size=SUBSET_SIZE, replace=False))
                X_search, y_search = X_train[idx], y_train[idx]

                with contextlib.redirect_stdout(io.StringIO()):
                    tree, _, _, diag = genetic_programming(
                        X_search,
                        y_search,
                        random_seed=seed,
                        variant="full",
                        variable_dimensions=var_dims,
                        constant_optimization_method="l-bfgs-b",
                        max_evaluations=BUDGET,
                        return_diagnostics=True,
                        **cfg,
                    )

                preds = evaluate(tree, X_val)
                val_rmse = float(np.sqrt(np.mean((preds - y_val) ** 2)))
                val_nrmse = val_rmse / val_std

                rows.append(
                    {
                        "config": config_name,
                        "benchmark": benchmark,
                        "equation": equation,
                        "seed": seed,
                        "validation_rmse": val_rmse,
                        "validation_nrmse": val_nrmse,
                        "tree_size": tree.size(),
                        "tree_depth": tree.depth(),
                        "function_evaluations": diag["function_evaluations"],
                        "gradient_evaluations": diag["gradient_evaluations"],
                        "total_evaluations": diag["total_evaluations"],
                        "invalid_rate_after_pct": diag["invalid_rate_after_pct"],
                        "expression": tree.to_string(),
                    }
                )

    summary = []
    for config_name in CANDIDATE_CONFIGS:
        c_rows = [r for r in rows if r["config"] == config_name]
        val_nrmses = [r["validation_nrmse"] for r in c_rows]
        summary.append(
            {
                "config": config_name,
                "runs": len(c_rows),
                "mean_val_nrmse": float(np.mean(val_nrmses)),
                "median_val_nrmse": float(np.median(val_nrmses)),
                "mean_tree_size": float(np.mean([r["tree_size"] for r in c_rows])),
                "mean_grad_evals": float(
                    np.mean([r["gradient_evaluations"] for r in c_rows])
                ),
                "mean_total_evals": float(
                    np.mean([r["total_evaluations"] for r in c_rows])
                ),
                "max_invalid_after_pct": float(
                    max(r["invalid_rate_after_pct"] for r in c_rows)
                ),
            }
        )

    summary.sort(key=lambda s: (s["mean_val_nrmse"], s["median_val_nrmse"]))

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "note": "Selected strictly using validation_nrmse (test split never accessed).",
                "equations": [f"{b}/{e}" for b, e in EQUATIONS],
                "seeds": SEEDS,
                "subset_size": SUBSET_SIZE,
                "budget": BUDGET,
                "summary": summary,
                "best_config": summary[0]["config"],
            },
            f,
            indent=2,
        )

    print("=" * 98)
    print(
        "VALIDATION-ONLY CONFIG SELECTION (6 equations x 5 seeds = 30 runs/config, budget=1000)"
    )
    print("=" * 98)
    print(
        f"{'Config':26s} | {'MeanVal':>8s} | {'MedVal':>8s} | {'Size':>5s} | "
        f"{'GradE':>6s} | {'TotE':>6s} | {'MaxInv%':>7s}"
    )
    print("-" * 98)
    for s in summary:
        print(
            f"{s['config']:26s} | {s['mean_val_nrmse']:8.4f} | {s['median_val_nrmse']:8.4f} | "
            f"{s['mean_tree_size']:5.2f} | {s['mean_grad_evals']:6.1f} | "
            f"{s['mean_total_evals']:6.1f} | {s['max_invalid_after_pct']:7.2f}"
        )

    print(f"\nBest validation config: {summary[0]['config']}")
    print(f"Saved CSV:  {OUTPUT_CSV}")
    print(f"Saved JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
