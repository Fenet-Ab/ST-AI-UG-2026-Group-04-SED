
"""Generate metric summaries from all successful experimental runs."""

from pathlib import Path

import pandas as pd


RESULTS = Path("results")
OUTPUT = RESULTS / "metrics"
OUTPUT.mkdir(parents=True, exist_ok=True)


def generate_summary(
    source_file,
    output_file,
    group_columns,
    metric_columns,
):
    source_path = RESULTS / source_file
    df = pd.read_csv(source_path)

    # Include successful runs only.
    df = df[df["status"] == "success"].copy()

    if df.empty:
        raise ValueError(f"No successful runs found in {source_file}")

    # Check that all requested columns exist.
    missing = [
        col for col in group_columns + metric_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {source_file}: {missing}"
        )

    # Convert metric columns to numeric values.
    for col in metric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Calculate mean and sample standard deviation.
    summary = (
        df.groupby(group_columns)[metric_columns]
        .agg(["mean", "std"])
    )

    # Flatten the resulting multi-level column names.
    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    # Include the number of runs represented by each group.
    counts = (
        df.groupby(group_columns)
        .size()
        .reset_index(name="run_count")
    )

    summary = summary.merge(counts, on=group_columns)

    output_path = OUTPUT / output_file
    summary.to_csv(output_path, index=False)

    print(f"\nCreated: {output_path}")
    print(f"Summary groups: {len(summary)}")
    print(summary.to_string(index=False))


# --------------------------------------------------
# 1. Historical ablation experiment
# --------------------------------------------------

generate_summary(
    source_file="ablation_feynman_repeated.csv",
    output_file="ablation_metrics_summary.csv",
    group_columns=["method"],
    metric_columns=[
        "test_rmse",
        "test_nrmse",
        "test_mae",
        "test_r2",
        "validation_nrmse",
        "runtime_seconds",
        "tree_size",
        "tree_depth",
    ],
)


# --------------------------------------------------
# 2. Historical noise experiment (pre-Pi)
# --------------------------------------------------

generate_summary(
    source_file="noise_feynman_repeated_v2.csv",
    output_file="noise_metrics_summary.csv",
    group_columns=["method", "noise_level"],
    metric_columns=[
        "test_rmse_clean",
        "test_nrmse_clean",
        "test_mae_clean",
        "test_r2_clean",
        "validation_nrmse_clean",
        "runtime_seconds",
        "tree_size",
        "tree_depth",
    ],
)


# --------------------------------------------------
# 3. Pi-enabled focused experiment
# --------------------------------------------------

generate_summary(
    source_file="pi_feynman_II_3_24.csv",
    output_file="pi_metrics_summary.csv",
    group_columns=["method", "noise_level"],
    metric_columns=[
        "test_rmse_clean",
        "test_nrmse_clean",
        "test_mae_clean",
        "test_r2_clean",
        "validation_nrmse_clean",
        "runtime_seconds",
        "tree_size",
        "tree_depth",
    ],
)


print("\nAll metric summaries generated successfully.")
