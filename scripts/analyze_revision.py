"""Tables, paired tests and the accuracy-size figure for the revised paper.

Statistics follow three rules:
- The equation is the unit of replication. Seeds and noise levels of the same
  equation are not independent, so they are aggregated before testing.
- A failed run counts as unsolved with infinite error, never as missing.
- Errors are summarized by medians. One diverging prediction outside the
  training range would dominate a mean.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.benchmark_methods import (
    ABLATION_METHODS,
    COMPARISON_METHODS,
    tuning_equations,
)

REFERENCE = "Full VRC-GP"
SOLVED_R2 = 0.999
RUN_KEYS = ["benchmark", "equation", "noise_sigma", "seed", "method"]


def load_runs(paths):
    """Load result files, mapping failures to unsolved runs."""
    runs = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    runs = runs.drop_duplicates(RUN_KEYS, keep="last")

    failed = runs["status"] != "success"
    for column in ("test_nrmse", "extrapolation_nrmse"):
        runs[column] = pd.to_numeric(runs[column], errors="coerce")
        runs[column] = runs[column].fillna(np.inf)
    runs.loc[failed, ["test_nrmse", "extrapolation_nrmse"]] = np.inf

    runs["has_units"] = runs["matches_target_unit"].notna()

    # NMSE = MSE / Var(y) = 1 - R^2.
    runs["nmse"] = runs["test_nrmse"] ** 2
    runs["extrapolation_nmse"] = runs["extrapolation_nrmse"] ** 2
    runs["solved"] = runs["nmse"] < 1.0 - SOLVED_R2
    runs["extrapolated"] = runs["extrapolation_nmse"] < 1.0 - SOLVED_R2
    for column in ("recovered", "unit_consistent", "matches_target_unit"):
        runs[column] = runs[column].astype(str).str.lower().eq("true")
    runs["single_node"] = runs["node_count"] == 1
    runs["failed"] = failed
    return runs


def keep_complete(runs, methods):
    """Keep only the (equation, noise, seed) cells that every method has run."""
    runs = runs[runs["method"].isin(methods)]
    cell = ["benchmark", "equation", "noise_sigma", "seed"]
    count = runs.groupby(cell)["method"].transform("nunique")
    return runs[count == len(methods)]


def has_extrapolation(runs):
    """Whether any run was tested outside the training range."""
    return bool(np.isfinite(runs["extrapolation_nrmse"]).any())


def summarize(runs, methods):
    """One row per method, averaged over equations (each weighted equally)."""
    rates = [
        "solved", "recovered", "extrapolated", "matches_target_unit",
        "single_node", "failed",
    ]
    by_equation = runs.groupby(["method", "benchmark", "equation"])
    table = (100 * by_equation[rates].mean()).groupby("method").mean()
    medians = by_equation[
        ["nmse", "extrapolation_nmse", "node_count", "runtime_seconds"]
    ].median().groupby("method").median()
    table = table.join(medians)
    # Measures without data for this benchmark are not applicable, not zero.
    if not has_extrapolation(runs):
        table[["recovered", "extrapolated", "extrapolation_nmse"]] = np.nan
    if not runs["has_units"].any():
        table["matches_target_unit"] = np.nan
    table["runs"] = runs.groupby("method").size()
    table["equations"] = runs.groupby("method")["equation"].nunique()
    return table.reindex(methods)


def rank_biserial(difference):
    """Matched-pairs rank-biserial correlation; positive favours REFERENCE."""
    difference = difference[difference != 0]
    if difference.size == 0:
        return 0.0
    ranks = rankdata(np.abs(difference))
    return float(np.sum(ranks * np.sign(difference)) / ranks.sum())


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    scaled = p_values[order] * np.arange(len(p_values), 0, -1)
    adjusted = np.empty_like(scaled)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def paired_tests(runs, methods):
    """Two-sided Wilcoxon tests of REFERENCE against every other method.

    Errors enter as log10 NMSE, clipped to [1e-12, 1e2] so that exact and
    failed runs stay finite. Values are averaged within an equation.
    """
    runs = runs.assign(
        log_nmse=np.log10(runs["nmse"].clip(1e-12, 1e2)),
        log_extrapolation=np.log10(
            runs["extrapolation_nmse"].clip(1e-12, 1e2)
        ),
    )
    rows = []
    metrics = ["log_nmse", "node_count"]
    if has_extrapolation(runs):
        metrics.insert(1, "log_extrapolation")
    for metric in metrics:
        table = runs.pivot_table(
            index=["benchmark", "equation"], columns="method",
            values=metric, aggfunc="mean",
        )
        block = []
        for other in methods:
            if other == REFERENCE:
                continue
            difference = (table[other] - table[REFERENCE]).dropna().to_numpy()
            # Differences below this size are numerical noise.
            difference = np.where(np.abs(difference) < 1e-9, 0, difference)
            p = (
                wilcoxon(difference, zero_method="wilcox").pvalue
                if np.any(difference) else 1.0
            )
            block.append({
                "metric": metric, "compared_with": other,
                "equations": len(difference),
                "reference_better": int((difference > 0).sum()),
                "tied": int((difference == 0).sum()),
                "reference_worse": int((difference < 0).sum()),
                "rank_biserial": rank_biserial(difference), "p": p,
            })
        for row, value in zip(block, holm([row["p"] for row in block])):
            row["p_holm"] = value
        rows += block
    return pd.DataFrame(rows)


def plot_error_against_size(table, path):
    """Median test error against median expression size, one marker a method."""
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    others = iter(zip("osD^vPXh", (
        "#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9", "#8c564b",
        "#555555", "#a89200",
    )))
    for method, row in table.iterrows():
        marker, color = (
            ("*", "#c0392b") if method == REFERENCE else next(others)
        )
        axis.scatter(
            row["node_count"], max(row["nmse"], 1e-12), label=method,
            marker=marker, color=color,
            s=170 if method == REFERENCE else 60, zorder=3,
        )
    axis.set_yscale("log")
    # Median sizes range from a few nodes to more than a hundred.
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axis.xaxis.set_major_formatter(ScalarFormatter())
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xlabel("Median expression size (nodes)")
    axis.set_ylabel("Median test NMSE")
    axis.margins(x=0.1, y=0.12)
    axis.grid(alpha=0.3)
    axis.legend(
        loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8,
        frameon=False,
    )
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+", help="baseline_results.csv files")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--label", default="",
        help="prefix for the output names, for example to mark a budget",
    )
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_runs = load_runs(args.inputs)
    everything = pd.Series(True, index=all_runs.index)
    held_out = (all_runs["benchmark"] == "feynman") & ~all_runs[
        "equation"
    ].isin(tuning_equations())
    # "untuned" repeats the comparison without the equations used for tuning.
    groups = {
        "comparison": (COMPARISON_METHODS, everything),
        "untuned": (COMPARISON_METHODS, held_out),
        "ablation": ([REFERENCE, *ABLATION_METHODS], everything),
    }

    for (benchmark, sigma), cell in all_runs.groupby(
        ["benchmark", "noise_sigma"]
    ):
        present = set(cell["method"])
        for group, (wanted, selected) in groups.items():
            methods = [m for m in wanted if m in present]
            if REFERENCE not in methods or len(methods) < 2:
                continue
            runs = keep_complete(cell[selected[cell.index]], methods)
            if runs.empty:
                continue
            name = f"{args.label}{benchmark}_{group}_noise_{sigma:g}"
            table = summarize(runs, methods)
            tests = paired_tests(runs, methods)
            table.to_csv(output / f"{name}_summary.csv")
            tests.to_csv(output / f"{name}_tests.csv", index=False)
            plot_error_against_size(table, output / f"{name}_error_size.pdf")
            print(f"\n== {name} ==\n{table.round(4).to_string()}")
            print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
