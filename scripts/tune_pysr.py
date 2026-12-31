"""Choose PySR's settings by random search on validation data.

Stage 1 runs every setting once per tuning equation with 10,000 evaluations.
Stage 2 runs the best settings of stage 1 with new seeds at 10,000 and 100,000
evaluations. PySR with and without units is tuned separately. Each search is
scored under all three of PySR's rules for picking one expression from its
list of candidates, which needs no extra evaluations.

A setting is scored by the mean log10 NMSE on validation data, the measure
used for the statistical tests of the paper. Test data are never read. The
seeds differ from the seeds of the reported runs.

Resumable: rerun the same command to continue.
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
from src.vrc_gp.data_loader import load_problem, load_units

SELECTION_RULES = ("best", "accuracy", "score")
TRAINING_SAMPLES = 1000
STAGE_1_SEEDS = (1000,)
STAGE_2_SEEDS = (1001, 1002)
STAGE_2_SETTINGS = 3
# Seconds per run and evaluation budget; typical runs take 3 and 20 s.
TIME_LIMITS = {10_000: 180, 100_000: 600}
RUNS_PER_WORKER = 150
FIELDS = [
    "stage", "units", "budget", "setting", "equation", "seed", "rule",
    "nmse", "complexity", "evaluations", "seconds", "error",
]
KEY = ["stage", "units", "budget", "setting", "equation", "seed"]

# The first value of each option is the one used before this search.
SPACE = {
    "populations": [4, 1, 2, 8, 15],
    "population_size": [27, 50, 100],
    "tournament_size": [15, 5, 8],
    "maxsize": [30, 20],
    "target_iterations": [20, 5, 60],
    "optimize_probability": [0.14, 0.5, 1.0],
    "weight_optimize": [0.0, 0.002, 0.02],
    "optimizer_nrestarts": [2, 0],
    "adaptive_parsimony_scaling": [1040.0, 20.0, 100.0],
    "parsimony": [0.0, 1e-3],
    "precision": [32, 64],
}
ADAPTER_ARGUMENTS = (
    "populations", "population_size", "tournament_size", "maxsize",
    "target_iterations",
)


# PySR recommends limiting exponents to a single constant or variable.
SIMPLE_EXPONENTS = {"^": (-1, 1)}


def draw_settings(count, constrained_count):
    """The previous setting and random ones, without and with the constraint."""
    free = draw_group(count, seed=0)
    constrained = draw_group(constrained_count, seed=1)
    return free + [
        {**setting, "constraints": SIMPLE_EXPONENTS}
        for setting in constrained
    ]


def draw_group(count, seed):
    """The previous setting followed by count - 1 random ones."""
    rng = np.random.default_rng(seed)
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
    """Split a setting into adapter arguments and PySR options."""
    arguments = {name: setting[name] for name in ADAPTER_ARGUMENTS}
    arguments["search_options"] = {
        name: value for name, value in setting.items()
        if name not in ADAPTER_ARGUMENTS
    }
    return arguments


def failed_rows(job, error):
    row = dict(zip(KEY, job[0]))
    return [
        {**row, "rule": rule, "nmse": np.inf, "error": error}
        for rule in SELECTION_RULES
    ]


def run_once(job):
    """Run one search and score it under every selection rule."""
    from src.vrc_gp.baselines import PySRBaseline

    key, setting = job
    row = dict(zip(KEY, key))
    try:
        data = load_problem(row["equation"], sigma=0.0, seed=row["seed"])
        X, y = data["train"]
        index = np.random.default_rng(row["seed"]).choice(
            len(y), min(TRAINING_SAMPLES, len(y)), replace=False
        )
        X_val, y_val = data["validation"]
        units = {}
        if row["units"]:
            inputs, target = load_units(row["equation"], "feynman")
            units = {"variable_dimensions": inputs, "target_dimension": target}
        baseline = PySRBaseline(
            random_seed=row["seed"], max_evaluations=row["budget"],
            **units, **adapter_arguments(setting),
        ).fit(X[index], y[index])
    except Exception as error:
        return failed_rows(job, repr(error)[:300])

    rows = []
    for rule in SELECTION_RULES:
        baseline.model.set_params(model_selection=rule)
        try:
            residual = baseline.predict(X_val) - y_val
            nmse, error = float(np.mean(residual ** 2) / np.var(y_val)), ""
        except ValueError as problem:
            nmse, error = np.inf, repr(problem)[:300]
        rows.append({
            **row, "rule": rule, "nmse": nmse, "error": error,
            "complexity": baseline.model.get_best()["complexity"],
            "evaluations": baseline.total_evaluations,
            "seconds": round(baseline.runtime, 3),
        })
    return rows


def run_jobs(jobs, path):
    done = set()
    if path.exists():
        done = set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))
    pending = [job for job in jobs if job[0] not in done]
    print(f"{len(pending)} of {len(jobs)} runs to do", flush=True)
    if not pending:
        return
    new = not path.exists()
    # One worker: a Julia process needs about 1 GB. Restarting it now and then
    # returns memory to the system.
    context = multiprocessing.get_context("spawn")
    pool = None
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        if new:
            writer.writeheader()
        try:
            for number, job in enumerate(pending):
                if pool is None or number % RUNS_PER_WORKER == 0:
                    if pool is not None:
                        pool.terminate()
                    pool = context.Pool(1)
                limit = TIME_LIMITS[job[0][KEY.index("budget")]]
                try:
                    rows = pool.apply_async(run_once, (job,)).get(limit)
                except multiprocessing.TimeoutError:
                    # Some settings never use up their evaluation budget.
                    pool.terminate()
                    pool = None
                    rows = failed_rows(
                        job, f"No result after {limit} seconds."
                    )
                writer.writerows(rows)
                file.flush()
        finally:
            if pool is not None:
                pool.terminate()


def rank(results):
    """Mean score of every setting and rule, best first."""
    results = results.assign(
        score=np.log10(results["nmse"].clip(1e-12, 1e2)),
        solved=100.0 * (results["nmse"] < 1e-3),
    )
    return results.groupby(["setting", "rule"]).agg(
        score=("score", "mean"), solved=("solved", "mean"),
        complexity=("complexity", "median"), seconds=("seconds", "median"),
        runs=("nmse", "size"),
    ).sort_values("score")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", type=int, default=24)
    parser.add_argument("--constrained-settings", type=int, default=8)
    parser.add_argument("--equations", type=int, default=20)
    parser.add_argument("--output-dir", default="results/revision/pysr_tuning")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "runs.csv"
    settings = draw_settings(args.settings, args.constrained_settings)
    equations = tuning_equations(args.equations)

    run_jobs([
        ((1, units, 10_000, number, equation, seed), settings[number])
        for number in range(len(settings))
        for units in (False, True)
        for equation in equations
        for seed in STAGE_1_SEEDS
    ], path)

    chosen = {}
    for units in (False, True):
        runs = pd.read_csv(path)
        first = rank(runs[(runs["stage"] == 1) & (runs["units"] == units)])
        print(f"\nStage 1, units={units}\n{first.round(3).to_string()}")
        order = first.index.get_level_values("setting").unique()
        finalists = list(order[:STAGE_2_SETTINGS])
        # The previous setting stays in, so that the gain can be measured.
        if 0 not in finalists:
            finalists.append(0)
        run_jobs([
            ((2, units, budget, int(number), equation, seed),
             settings[number])
            for budget in (10_000, 100_000)
            for number in finalists
            for equation in equations
            for seed in STAGE_2_SEEDS
        ], path)
        runs = pd.read_csv(path)
        second = runs[(runs["stage"] == 2) & (runs["units"] == units)]
        for budget, part in second.groupby("budget"):
            print(f"\nStage 2, units={units}, budget={budget}\n"
                  f"{rank(part).round(3).to_string()}")
        final = rank(second)
        print(f"\nStage 2, units={units}, both budgets\n"
              f"{final.round(3).to_string()}", flush=True)
        number, rule = final.index[0]
        chosen["PySR (units)" if units else "PySR"] = {
            "setting": int(number), "model_selection": rule,
            **settings[number],
        }
    (output / "chosen.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
