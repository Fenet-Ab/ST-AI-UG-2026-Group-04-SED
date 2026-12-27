"""Choose Operon's settings by random search on validation data.

Same protocol as scripts/tune_pysr.py: the same 20 Feynman equations, number of
settings, seeds, score and two stages, so that Operon and PySR are tuned with
equal effort. Test data are never read. Resumable: rerun to continue.
"""

import argparse
import csv
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.benchmark_methods import tuning_equations
from scripts.tune_pysr import (
    STAGE_1_SEEDS, STAGE_2_SEEDS, STAGE_2_SETTINGS, TRAINING_SAMPLES,
)
from src.vrc_gp.baselines import OperonBaseline
from src.vrc_gp.data_loader import load_problem

FIELDS = [
    "stage", "budget", "setting", "equation", "seed", "nmse", "nodes",
    "evaluations", "seconds", "error",
]
KEY = FIELDS[:5]

# The first value of each option is the one used before this search.
SPACE = {
    "population_size": [100, 50, 200, 500],
    "optimizer_iterations": [3, 1, 5, 10],
    "tournament_size": [5, 3, 8],
    "max_length": [50, 30, 20],
    "max_depth": [10, 6],
    "mutation_probability": [0.25, 0.5, 1.0],
    "local_search_probability": [1.0, 0.5, 0.2],
    "objectives": [["r2"], ["r2", "length"]],
}
ADAPTER_ARGUMENTS = (
    "population_size", "optimizer_iterations", "tournament_size",
    "max_length", "max_depth",
)


def draw_settings(count):
    """The previous setting followed by count - 1 random ones."""
    rng = np.random.default_rng(0)
    settings = [{name: values[0] for name, values in SPACE.items()}]
    while len(settings) < count:
        setting = {
            name: values[rng.integers(len(values))]
            for name, values in SPACE.items()
        }
        if setting not in settings:
            settings.append(setting)
    return settings


def adapter_arguments(setting):
    """Split a setting into adapter arguments and Operon options."""
    arguments = {name: setting[name] for name in ADAPTER_ARGUMENTS}
    arguments["search_options"] = {
        name: value for name, value in setting.items()
        if name not in ADAPTER_ARGUMENTS
    }
    return arguments


def run_once(job):
    key, setting = job
    row = dict(zip(KEY, key))
    try:
        data = load_problem(row["equation"], sigma=0.0, seed=row["seed"])
        X, y = data["train"]
        index = np.random.default_rng(row["seed"]).choice(
            len(y), min(TRAINING_SAMPLES, len(y)), replace=False
        )
        X_val, y_val = data["validation"]
        model = OperonBaseline(
            random_seed=row["seed"], max_evaluations=row["budget"],
            **adapter_arguments(setting),
        ).fit(X[index], y[index])
        residual = model.predict(X_val) - y_val
        nmse = float(np.mean(residual ** 2) / np.var(y_val))
        return {
            **row, "nmse": nmse if np.isfinite(nmse) else np.inf,
            "nodes": model.complexity, "evaluations": model.total_evaluations,
            "seconds": round(model.runtime, 2), "error": "",
        }
    except (RuntimeError, ValueError) as error:
        return {**row, "nmse": np.inf, "error": repr(error)[:300]}


def run_jobs(jobs, path, workers):
    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))
    pending = [job for job in jobs if job[0] not in done]
    print(f"{len(pending)} of {len(jobs)} runs to do", flush=True)
    new = not path.exists()
    with path.open("a", newline="") as file, multiprocessing.get_context(
        "spawn"
    ).Pool(workers) as pool:
        writer = csv.DictWriter(file, FIELDS)
        if new:
            writer.writeheader()
        for row in pool.imap_unordered(run_once, pending):
            writer.writerow(row)
            file.flush()


def rank(results):
    """Mean score of every setting, best first."""
    return results.assign(
        score=np.log10(results["nmse"].clip(1e-12, 1e2)),
        solved=100.0 * (results["nmse"] < 1e-3),
    ).groupby("setting").agg(
        score=("score", "mean"), solved=("solved", "mean"),
        nodes=("nodes", "median"), evaluations=("evaluations", "mean"),
        seconds=("seconds", "median"), runs=("nmse", "size"),
    ).sort_values("score")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", type=int, default=32)
    parser.add_argument("--equations", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", default="results/revision/operon_tuning")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "runs.csv"
    settings = draw_settings(args.settings)
    equations = tuning_equations(args.equations)

    run_jobs([
        ((1, 10_000, number, equation, seed), settings[number])
        for number in range(len(settings))
        for equation in equations
        for seed in STAGE_1_SEEDS
    ], path, args.workers)
    runs = pd.read_csv(path)
    first = rank(runs[runs["stage"] == 1])
    print(f"\nStage 1\n{first.round(3).to_string()}")

    finalists = [int(number) for number in first.index[:STAGE_2_SETTINGS]]
    # The previous setting stays in, so that the gain can be measured.
    if 0 not in finalists:
        finalists.append(0)
    run_jobs([
        ((2, budget, number, equation, seed), settings[number])
        for budget in (10_000, 100_000)
        for number in finalists
        for equation in equations
        for seed in STAGE_2_SEEDS
    ], path, args.workers)
    runs = pd.read_csv(path)
    second = runs[runs["stage"] == 2]
    for budget, part in second.groupby("budget"):
        print(f"\nStage 2, budget={budget}\n{rank(part).round(3).to_string()}")
    final = rank(second)
    print(f"\nStage 2, both budgets\n{final.round(3).to_string()}")
    number = int(final.index[0])
    chosen = {"setting": number, **settings[number]}
    (output / "chosen.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
