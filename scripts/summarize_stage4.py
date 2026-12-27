
"""Summarize Stage 4 VRC-GP results using mean and standard deviation."""

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RESULTS = PROJECT_ROOT / "results" / "four_way_ablation_stage4.csv"
DEFAULT_RECOVERY = PROJECT_ROOT / "results" / "symbolic_recovery_stage4.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "stage4_summary.csv"

METRICS = [
    "runtime_seconds",
    "tree_size",
    "tree_depth",
    "train_rmse",
    "train_nrmse",
    "train_nmse",
    "validation_rmse",
    "validation_nrmse",
    "validation_nmse",
    "test_rmse",
    "test_nrmse",
    "test_nmse",
    "test_mae",
    "test_r2",
]

RECOVERY_METRICS = [
    "exact_symbolic",
    "equivalent_1e-6",
    "equivalent_1e-3",
]


def load_results(path):
    """Load successful experiment runs."""

    if not path.exists():
        raise FileNotFoundError(
            f"Experiment results not found: {path}"
        )

    df = pd.read_csv(path)

    required = {
        "dataset",
        "method",
        "seed",
        "status",
        *METRICS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    successful = df[df["status"] == "success"].copy()

    if successful.empty:
        raise ValueError("No successful experiment runs found.")

    return successful


def load_recovery(path):
    """Load valid symbolic recovery results."""

    if not path.exists():
        print("\nSymbolic recovery file not found.")
        print("Recovery rates will be omitted.")
        return None

    recovery = pd.read_csv(path)

    required = {
        "dataset",
        "method",
        "analysis_error",
        *RECOVERY_METRICS,
    }

    missing = required - set(recovery.columns)

    if missing:
        raise ValueError(
            f"Missing recovery columns: {sorted(missing)}"
        )

    # Pandas reads empty CSV cells as NaN by default.
    # Convert missing error messages to empty strings.
    recovery["analysis_error"] = (
        recovery["analysis_error"]
        .fillna("")
        .astype(str)
    )

    # Keep only expressions that were analyzed successfully.
    recovery["analysis_error"] = (
        recovery["analysis_error"].str.strip()
    )

    valid_recovery = recovery[
        recovery["analysis_error"] == ""
    ].copy()

    print("\n===== SYMBOLIC RECOVERY CHECK =====")
    print("Total recovery records:", len(recovery))
    print("Successfully analyzed:", len(valid_recovery))
    print(
        "Analysis errors:",
        len(recovery) - len(valid_recovery),
    )

    if valid_recovery.empty:
        print("No valid symbolic recovery results found.")
        return None

    return valid_recovery


def calculate_group_summary(df, group_columns):
    """Calculate mean and sample standard deviation."""

    available_metrics = [
        metric
        for metric in METRICS
        if metric in df.columns
    ]

    summary = (
        df.groupby(group_columns)[available_metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    return summary


def add_recovery_summary(summary, recovery, group_columns):
    """Add symbolic recovery rates and analyzed counts."""

    if recovery is None:
        return summary

    recovery_metrics = [
        metric
        for metric in RECOVERY_METRICS
        if metric in recovery.columns
    ]

    if not recovery_metrics:
        return summary

    recovery_summary = (
        recovery.groupby(group_columns)
        .agg(
            analyzed_expressions=("analysis_error", "size"),
            **{
                f"{metric}_rate": (metric, "mean")
                for metric in recovery_metrics
            },
        )
        .reset_index()
    )

    # Convert recovery proportions into percentages.
    for metric in recovery_metrics:
        column = f"{metric}_rate"
        recovery_summary[column] *= 100.0

    return summary.merge(
        recovery_summary,
        on=group_columns,
        how="left",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Calculate Stage 4 mean and standard deviation."
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_RESULTS),
        help="Stage 4 experiment CSV.",
    )

    parser.add_argument(
        "--recovery",
        default=str(DEFAULT_RECOVERY),
        help="Stage 4 symbolic recovery CSV.",
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output summary CSV.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    recovery_path = Path(args.recovery)
    output_path = Path(args.output)

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if not recovery_path.is_absolute():
        recovery_path = PROJECT_ROOT / recovery_path

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    # Load successful experiment results.
    df = load_results(input_path)

    print("\n===== STAGE 4 SUMMARY =====")
    print("Successful experiment runs:", len(df))

    # Load symbolic recovery results.
    recovery = load_recovery(recovery_path)

    # Dataset-level summary.
    dataset_summary = calculate_group_summary(
        df,
        ["dataset", "method"],
    )

    dataset_summary = add_recovery_summary(
        dataset_summary,
        recovery,
        ["dataset", "method"],
    )

    # Overall summary across all datasets and seeds.
    overall_summary = calculate_group_summary(
        df,
        ["method"],
    )

    overall_summary = add_recovery_summary(
        overall_summary,
        recovery,
        ["method"],
    )

    dataset_summary["summary_level"] = "dataset"
    overall_summary["summary_level"] = "overall"

    # Combine both summary levels.
    combined = pd.concat(
        [dataset_summary, overall_summary],
        ignore_index=True,
        sort=False,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(output_path, index=False)

    print("\n===== OVERALL METHOD SUMMARY =====")

    display_columns = [
        "method",
        "test_rmse_mean",
        "test_rmse_std",
        "test_nrmse_mean",
        "test_nrmse_std",
        "test_nmse_mean",
        "test_nmse_std",
        "tree_size_mean",
        "tree_size_std",
        "exact_symbolic_rate",
        "equivalent_1e-6_rate",
        "equivalent_1e-3_rate",
        "analyzed_expressions",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in overall_summary.columns
    ]

    print(
        overall_summary[available_columns].to_string(
            index=False
        )
    )

    print("\nSummary saved to:", output_path)
    print("\nSTAGE 4 SUMMARY COMPLETE")


if __name__ == "__main__":
    main()
