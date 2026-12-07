
import pandas as pd
from pathlib import Path

RESULTS = Path("results")
OUTPUT = RESULTS / "discovered_equations"
OUTPUT.mkdir(parents=True, exist_ok=True)


def export_best(source_file, experiment_name, validation_column):
    df = pd.read_csv(RESULTS / source_file)

    df = df[df["status"] == "success"].copy()
    df = df.dropna(subset=["equation", validation_column])

    if df.empty:
        print(f"No valid records: {source_file}")
        return pd.DataFrame()

    group_columns = ["dataset", "method"]

    # Select the best seed separately for each noise level.
    if "noise_level" in df.columns:
        group_columns.append("noise_level")

    indices = df.groupby(group_columns)[validation_column].idxmin()

    best = df.loc[indices].copy()

    best["experiment"] = experiment_name
    best["selection_metric"] = validation_column
    best["validation_nrmse"] = best[validation_column]

    columns = [
        "experiment",
        "dataset",
        "method",
        "seed",
        "equation",
        "tree_size",
        "tree_depth",
        "selection_metric",
        "validation_nrmse",
    ]

    if "noise_level" in best.columns:
        columns.append("noise_level")

    if "runtime_seconds" in best.columns:
        columns.append("runtime_seconds")

    return best[columns]


experiments = [
    (
        "ablation_feynman_repeated.csv",
        "Historical ablation (pre-Pi)",
        "validation_nrmse",
    ),
    (
        "noise_feynman_repeated_v2.csv",
        "Historical noise (pre-Pi)",
        "validation_nrmse_clean",
    ),
    (
        "pi_feynman_II_3_24.csv",
        "Pi-enabled focused experiment",
        "validation_nrmse_clean",
    ),
]

frames = []

for filename, name, metric in experiments:
    result = export_best(filename, name, metric)

    if not result.empty:
        frames.append(result)

all_results = pd.concat(frames, ignore_index=True)

csv_path = OUTPUT / "best_discovered_equations.csv"
md_path = OUTPUT / "best_discovered_equations.md"

all_results.to_csv(csv_path, index=False)

with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Best Discovered Equations\n\n")
    f.write(
        "Expressions are selected using the lowest validation NRMSE "
        "for each dataset and method within each experiment.\n\n"
    )

    for experiment, group in all_results.groupby("experiment"):
        f.write(f"## {experiment}\n\n")

        for _, row in group.iterrows():
            f.write(f"### {row['dataset']} — {row['method']}\n\n")
            f.write(f"- Seed: {row['seed']}\n")
            f.write(f"- Equation: `{row['equation']}`\n")
            f.write(f"- Tree size: {row['tree_size']}\n")
            f.write(f"- Tree depth: {row['tree_depth']}\n")
            f.write(
                f"- Validation NRMSE: "
                f"{row['validation_nrmse']:.8f}\n\n"
            )

print("Export completed successfully.")
print("CSV:", csv_path)
print("Markdown:", md_path)
print("Total selected expressions:", len(all_results))
