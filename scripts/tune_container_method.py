"""Choose the settings of uDSR or AI Feynman on the tuning equations.

Uses the equations, training subsets and score of scripts/tune_pysr.py: the
mean log10 NMSE on validation data. Test data are never read.
Resumable: rerun the same command to continue.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.benchmark_methods import tuning_equations
from scripts.tune_pysr import TRAINING_SAMPLES
from src.vrc_gp.baselines import AIFeynmanBaseline, UDSRBaseline
from src.vrc_gp.data_loader import load_problem, load_units

METHODS = {"udsr": UDSRBaseline, "ai_feynman": AIFeynmanBaseline}
SETTINGS = {
    "udsr": [
        {"batch_size": 100, "gp_generations": 10},
        {"batch_size": 50, "gp_generations": 10},
        {"batch_size": 100, "gp_generations": 25},
        {"batch_size": 200, "gp_generations": 0},
        {"batch_size": 50, "gp_generations": 10, "polynomial_degree": 2},
        {"batch_size": 50, "gp_generations": 10, "polynomial_terms": 5},
    ],
    # A longer brute-force search leaves less time for the later steps.
    "ai_feynman": [
        {"brute_force_seconds": 10, "time_limit": 300},
        {"brute_force_seconds": 3, "time_limit": 300},
        {"brute_force_seconds": 30, "time_limit": 300},
    ],
}
FIELDS = [
    "setting", "equation", "seed", "nmse", "nodes", "evaluations",
    "seconds", "error",
]


def run_once(job):
    method, number, equation, seed, budget = job
    data = load_problem(equation, sigma=0.0, seed=seed)
    X, y = data["train"]
    index = np.random.default_rng(seed).choice(
        len(y), min(TRAINING_SAMPLES, len(y)), replace=False
    )
    X_val, y_val = data["validation"]
    row = {"setting": number, "equation": equation, "seed": seed}
    units = {}
    if method == "ai_feynman":
        inputs, target = load_units(equation, "feynman")
        units = {"variable_dimensions": inputs, "target_dimension": target}
    try:
        model = METHODS[method](
            random_seed=seed, max_evaluations=budget, **units,
            **SETTINGS[method][number],
        ).fit(X[index], y[index])
        residual = model.predict(X_val) - y_val
        return {
            **row, "nmse": float(np.mean(residual ** 2) / np.var(y_val)),
            "nodes": model.complexity, "evaluations": model.total_evaluations,
            "seconds": round(model.runtime, 1), "error": "",
        }
    except (RuntimeError, ValueError) as error:
        return {**row, "nmse": np.inf, "error": repr(error)[-300:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method", choices=sorted(METHODS))
    parser.add_argument("--equations", type=int, default=20)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--output-dir", help="default: results/revision/<method>_tuning"
    )
    args = parser.parse_args()
    settings = SETTINGS[args.method]

    output = Path(
        args.output_dir or f"results/revision/{args.method}_tuning"
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "runs.csv"
    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[["setting", "equation"]].itertuples(
            index=False, name=None))
    # All settings run on one equation before the next one starts, so that a
    # partial search is still balanced.
    jobs = [
        (args.method, number, equation, 1000, args.budget)
        for equation in tuning_equations(args.equations)
        for number in range(len(settings))
        if (number, equation) not in done
    ]
    new = not path.exists()
    with path.open("a", newline="") as file, ThreadPoolExecutor(
        args.workers
    ) as pool:
        writer = csv.DictWriter(file, FIELDS)
        if new:
            writer.writeheader()
        for row in pool.map(run_once, jobs):
            writer.writerow(row)
            file.flush()

    runs = pd.read_csv(path)
    runs["score"] = np.log10(runs["nmse"].clip(1e-12, 1e2))
    runs["solved"] = 100.0 * (runs["nmse"] < 1e-3)
    table = runs.groupby("setting").agg(
        score=("score", "mean"), solved=("solved", "mean"),
        nodes=("nodes", "median"), evaluations=("evaluations", "mean"),
        seconds=("seconds", "median"), runs=("nmse", "size"),
    ).sort_values("score")
    print(table.round(3).to_string())
    print(json.dumps(settings[int(table.index[0])]))


if __name__ == "__main__":
    main()
