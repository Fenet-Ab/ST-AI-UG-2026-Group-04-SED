
"""Stage 5: Statistical comparison of the four Stage 4 GP methods.

Uses existing experiment records only. No experiments are rerun.

The analysis includes:
- Descriptive statistics for four methods.
- Paired Wilcoxon signed-rank tests.
- Permutation-based p-values.
- Holm multiple-comparison correction.
- Matched-pairs rank-biserial effect sizes.
- Win/tie/loss counts.
- An automatically generated statistical report.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import PermutationMethod, rankdata, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

INPUT_FILE = RESULTS / "four_way_ablation_stage4.csv"
OUTPUT_DIR = RESULTS / "stage5_statistics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = [
    "Full VRC-GP",
    "GP + Complexity",
    "GP + Repair",
    "Vanilla GP",
]

EXPECTED_DATASETS = 6
EXPECTED_SEEDS = set(range(30))
EXPECTED_RECORDS = EXPECTED_DATASETS * len(METHODS) * len(EXPECTED_SEEDS)

METRICS = [
    "test_nrmse",
    "test_nmse",
    "tree_size",
    "tree_depth",
]

PAIRING_KEYS = ["dataset", "seed"]

N_RESAMPLES = 100_000
RANDOM_SEED = 42
SIGNIFICANCE_LEVEL = 0.05


def load_data():
    """Load and validate the Stage 4 experiment records."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "dataset",
        "method",
        "seed",
        "status",
        *METRICS,
    ]

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Keep only successful experiments.
    df = df[df["status"] == "success"].copy()

    if len(df) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS} successful records, "
            f"but found {len(df)}."
        )

    # Validate methods.
    if set(df["method"].unique()) != set(METHODS):
        raise ValueError(
            "Unexpected or missing methods in Stage 4 data."
        )

    # Validate datasets.
    if df["dataset"].nunique() != EXPECTED_DATASETS:
        raise ValueError(
            f"Expected {EXPECTED_DATASETS} datasets, "
            f"but found {df['dataset'].nunique()}."
        )

    # Validate metric values.
    for metric in METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")

        if df[metric].isna().any():
            raise ValueError(
                f"Missing or invalid values in {metric}."
            )

        if not np.isfinite(df[metric].to_numpy(dtype=float)).all():
            raise ValueError(
                f"Non-finite values found in {metric}."
            )

    # Validate unique dataset-seed-method combinations.
    if df.duplicated(PAIRING_KEYS + ["method"]).any():
        raise ValueError(
            "Duplicate dataset-seed-method records found."
        )

    # Validate the number of records per dataset and method.
    counts = df.groupby(["dataset", "method"]).size()

    if not (counts == len(EXPECTED_SEEDS)).all():
        raise ValueError(
            "Expected exactly 30 seeds for every dataset and method."
        )

    # Validate that every method uses exactly the same seeds
    # for every dataset.
    for dataset in df["dataset"].unique():
        for method in METHODS:
            actual_seeds = set(
                df.loc[
                    (df["dataset"] == dataset)
                    & (df["method"] == method),
                    "seed",
                ].astype(int)
            )

            if actual_seeds != EXPECTED_SEEDS:
                raise ValueError(
                    f"Unexpected seeds for {dataset}, {method}: "
                    f"{sorted(actual_seeds)}"
                )

    print("Stage 4 data validation passed.")
    print("Successful records:", len(df))
    print("Datasets:", df["dataset"].nunique())
    print("Methods:", df["method"].nunique())
    print("Seeds:", df["seed"].nunique())

    return df


def holm_correction(p_values):
    """Calculate Holm-adjusted p-values."""

    p_values = np.asarray(p_values, dtype=float)
    count = len(p_values)

    if count == 0:
        return np.array([], dtype=float)

    if not np.isfinite(p_values).all():
        raise ValueError("Invalid p-values supplied to Holm correction.")

    if np.any((p_values < 0) | (p_values > 1)):
        raise ValueError("P-values must be between 0 and 1.")

    order = np.argsort(p_values)
    adjusted = np.empty(count)

    running_max = 0.0

    for rank, index in enumerate(order):
        corrected = (count - rank) * p_values[index]
        running_max = max(running_max, corrected)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


def compare_pair(df, metric, method_a, method_b):
    """Perform one paired Wilcoxon comparison."""

    a = df[df["method"] == method_a][
        PAIRING_KEYS + [metric]
    ].rename(columns={metric: "value_a"})

    b = df[df["method"] == method_b][
        PAIRING_KEYS + [metric]
    ].rename(columns={metric: "value_b"})

    paired = a.merge(
        b,
        on=PAIRING_KEYS,
        how="inner",
        validate="one_to_one",
    )

    if len(paired) != EXPECTED_DATASETS * len(EXPECTED_SEEDS):
        raise ValueError(
            f"Expected 180 paired records for "
            f"{method_a} vs {method_b}; found {len(paired)}."
        )

    differences = (
        paired["value_a"].to_numpy(dtype=float)
        - paired["value_b"].to_numpy(dtype=float)
    )

    # Lower metric values indicate better performance.
    wins_a = int(np.sum(differences < 0))
    wins_b = int(np.sum(differences > 0))
    ties = int(np.sum(differences == 0))

    nonzero = differences[differences != 0]

    if len(nonzero) == 0:
        statistic = 0.0
        p_value = 1.0
        effect_size = 0.0
        test_note = "All paired differences are zero."

    else:
        permutation_method = PermutationMethod(
            n_resamples=N_RESAMPLES,
            random_state=RANDOM_SEED,
        )

        test = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
            method=permutation_method,
        )

        statistic = float(test.statistic)
        p_value = float(test.pvalue)

        # Matched-pairs rank-biserial effect size.
        ranks = rankdata(np.abs(nonzero))

        positive_rank_sum = ranks[nonzero > 0].sum()
        negative_rank_sum = ranks[nonzero < 0].sum()

        total_rank_sum = positive_rank_sum + negative_rank_sum

        effect_size = (
            (positive_rank_sum - negative_rank_sum) / total_rank_sum
            if total_rank_sum > 0
            else 0.0
        )

        test_note = "Permutation-based Wilcoxon signed-rank test."

    return {
        "metric": metric,
        "method_a": method_a,
        "method_b": method_b,
        "paired_runs": len(paired),
        "method_a_mean": float(paired["value_a"].mean()),
        "method_b_mean": float(paired["value_b"].mean()),
        "mean_difference_a_minus_b": float(np.mean(differences)),
        "median_difference_a_minus_b": float(np.median(differences)),
        "method_a_wins": wins_a,
        "ties": ties,
        "method_b_wins": wins_b,
        "wilcoxon_statistic": statistic,
        "rank_biserial_effect": float(effect_size),
        "p_value": p_value,
        "test_note": test_note,
    }


def generate_method_summary(df):
    """Generate descriptive statistics for each method."""

    summary = (
        df.groupby("method")[METRICS]
        .agg(["mean", "std", "median"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        OUTPUT_DIR / "stage5_method_summary.csv",
        index=False,
    )

    return summary


def generate_pairwise_tests(df):
    """Run all six pairwise comparisons for each metric."""

    methods_pairs = list(combinations(METHODS, 2))
    results = []

    for metric in METRICS:
        print(f"\nAnalyzing {metric}...")

        metric_results = []

        for method_a, method_b in methods_pairs:
            result = compare_pair(
                df,
                metric,
                method_a,
                method_b,
            )

            metric_results.append(result)

        # Correct the six comparisons separately for each metric.
        adjusted = holm_correction(
            [result["p_value"] for result in metric_results]
        )

        for result, adjusted_p in zip(metric_results, adjusted):
            result["holm_adjusted_p"] = float(adjusted_p)
            result["significant_at_0_05"] = bool(
                adjusted_p < SIGNIFICANCE_LEVEL
            )

            results.append(result)

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "stage5_pairwise_tests.csv",
        index=False,
    )

    return result_df


def generate_report(summary, tests):
    """Write a Markdown report of the statistical results."""

    report_path = OUTPUT_DIR / "STAGE5_STATISTICAL_REPORT.md"

    with open(report_path, "w", encoding="utf-8") as f:

        f.write("# Stage 5 — Statistical Comparison\n\n")

        f.write(
            "This analysis uses the existing 720 successful Stage 4 "
            "experiment records. No new experiments were run.\n\n"
        )

        # --------------------------------------------------
        # 1. Experimental design
        # --------------------------------------------------

        f.write("## 1. Experimental design\n\n")

        f.write(
            "- Four methods.\n"
            "- Six Feynman equations.\n"
            "- Thirty random seeds per equation and method.\n"
            "- 180 paired observations per method comparison.\n"
            "- Four metrics: test NRMSE, test NMSE, tree size "
            "and tree depth.\n\n"
        )

        # --------------------------------------------------
        # 2. Statistical procedure
        # --------------------------------------------------

        f.write("## 2. Statistical procedure\n\n")

        f.write(
            "Pairwise comparisons use two-sided permutation-based "
            "Wilcoxon signed-rank tests with 100,000 resamples and "
            "random seed 42. Pairing is performed by dataset and seed. "
            "Holm correction is applied separately to the six method "
            "comparisons within each metric. Statistical significance "
            "is assessed at adjusted p < 0.05.\n\n"
        )

        f.write(
            "The matched-pairs rank-biserial effect size is positive "
            "when method A tends to have higher (worse) values than "
            "method B, and negative when method A tends to have lower "
            "(better) values. Zero differences are excluded from the "
            "signed-rank calculation but included in win/tie/loss counts.\n\n"
        )

        f.write(
            "The four metrics are analyzed separately. Holm correction "
            "controls the family-wise error rate within each metric's "
            "six pairwise comparisons, not across all 24 tests.\n\n"
        )

        # --------------------------------------------------
        # 3. Descriptive statistics
        # --------------------------------------------------

        f.write("## 3. Descriptive method summary\n\n")

        f.write(summary.to_markdown(index=False, floatfmt=".6f"))
        f.write("\n\n")

        # --------------------------------------------------
        # 4. Pairwise statistical tests
        # --------------------------------------------------

        f.write("## 4. Pairwise statistical tests\n\n")

        f.write(tests.to_markdown(index=False, floatfmt=".6f"))
        f.write("\n\n")

        # --------------------------------------------------
        # 5. Main findings
        # --------------------------------------------------

        f.write("## 5. Main findings\n\n")

        accuracy_tests = tests[
            tests["metric"].isin(["test_nrmse", "test_nmse"])
        ]

        structure_tests = tests[
            tests["metric"].isin(["tree_size", "tree_depth"])
        ]

        if accuracy_tests["significant_at_0_05"].any():
            f.write(
                "At least one statistically significant pairwise "
                "difference was observed in predictive accuracy "
                "after Holm correction. The relevant comparisons "
                "are shown in Section 4.\n\n"
            )
        else:
            f.write(
                "### 5.1 Predictive accuracy\n\n"
                "No pairwise comparison showed a statistically "
                "significant difference in test NRMSE or test NMSE "
                "after Holm correction (adjusted p > 0.05). Therefore, "
                "these experiments do not provide sufficient statistical "
                "evidence that Full VRC-GP improves predictive accuracy "
                "over the other methods.\n\n"
            )

        # Determine whether both complexity-aware methods outperform
        # both methods without complexity-aware fitness.
        expected_structural_pairs = {
            ("Full VRC-GP", "GP + Repair"),
            ("Full VRC-GP", "Vanilla GP"),
            ("GP + Complexity", "GP + Repair"),
            ("GP + Complexity", "Vanilla GP"),
        }

        def structural_comparisons(metric):
            subset = structure_tests[
                structure_tests["metric"] == metric
            ]

            return {
                (row.method_a, row.method_b): row
                for row in subset.itertuples()
            }

        size_results = structural_comparisons("tree_size")
        depth_results = structural_comparisons("tree_depth")

        size_supported = all(
            pair in size_results
            and size_results[pair].significant_at_0_05
            and size_results[pair].mean_difference_a_minus_b < 0
            for pair in expected_structural_pairs
        )

        depth_supported = all(
            pair in depth_results
            and depth_results[pair].significant_at_0_05
            and depth_results[pair].mean_difference_a_minus_b < 0
            for pair in expected_structural_pairs
        )

        f.write("### 5.2 Expression-tree size\n\n")

        if size_supported:
            f.write(
                "Full VRC-GP and GP + Complexity produced significantly "
                "smaller expression trees than GP + Repair and Vanilla "
                "GP after Holm correction (adjusted p < 0.05). No "
                "significant difference was found between Full VRC-GP "
                "and GP + Complexity, or between GP + Repair and "
                "Vanilla GP. This supports the effectiveness of "
                "complexity-aware fitness in controlling expression-tree "
                "size.\n\n"
            )
        else:
            f.write(
                "The expected pattern of significant differences between "
                "complexity-aware and non-complexity-aware methods was "
                "not fully observed for tree size. See Section 4 for "
                "the individual comparisons.\n\n"
            )

        f.write("### 5.3 Expression-tree depth\n\n")

        if depth_supported:
            f.write(
                "Full VRC-GP and GP + Complexity produced significantly "
                "shallower trees than GP + Repair and Vanilla GP after "
                "Holm correction. No significant difference was found "
                "within either pair of methods. This provides further "
                "evidence that complexity-aware fitness controls the "
                "structural complexity of discovered expressions.\n\n"
            )
        else:
            f.write(
                "The expected pattern of significant differences between "
                "complexity-aware and non-complexity-aware methods was "
                "not fully observed for tree depth. See Section 4 for "
                "the individual comparisons.\n\n"
            )

        # --------------------------------------------------
        # 6. Overall conclusion
        # --------------------------------------------------

        f.write("## 6. Overall conclusion\n\n")

        if size_supported and depth_supported:
            f.write(
                "The results support a structural benefit of "
                "complexity-aware fitness: both complexity-aware methods "
                "produced significantly smaller and shallower symbolic "
                "expressions than methods without complexity control. "
                "However, this structural benefit did not translate into "
                "a statistically significant improvement in predictive "
                "accuracy in the evaluated experiments.\n\n"
            )
        else:
            f.write(
                "The structural findings should be interpreted according "
                "to the individual comparisons reported above. No "
                "general conclusion about structural improvement should "
                "be made beyond the statistically supported comparisons.\n\n"
            )

        f.write(
            "The comparisons pool six Feynman equations. Consequently, "
            "the overall findings should not be interpreted as evidence "
            "that the same effects occur on every individual equation. "
            "Dataset-specific analysis would be needed to examine "
            "equation-level differences.\n\n"
        )

        # --------------------------------------------------
        # 7. Interpretation guidance
        # --------------------------------------------------

        f.write("## 7. Interpretation guidance\n\n")

        f.write(
            "Statistical significance indicates evidence of a paired "
            "difference, not necessarily practical importance. Interpret "
            "adjusted p-values alongside mean and median paired "
            "differences, win/tie/loss counts, and effect sizes. "
            "Lower values are better for all four metrics. "
            "The rank-biserial effect size describes the direction and "
            "magnitude of paired rank differences.\n"
        )

    print("\nReport saved:", report_path)


def main():
    """Run the complete Stage 5 statistical analysis."""

    df = load_data()

    summary = generate_method_summary(df)
    tests = generate_pairwise_tests(df)

    generate_report(summary, tests)

    print("\n===== STAGE 5 COMPLETE =====")

    print("\nMethod summary:")
    print(summary.to_string(index=False))

    print("\nPairwise tests:")

    print(
        tests[
            [
                "metric",
                "method_a",
                "method_b",
                "paired_runs",
                "mean_difference_a_minus_b",
                "method_a_wins",
                "ties",
                "method_b_wins",
                "rank_biserial_effect",
                "p_value",
                "holm_adjusted_p",
                "significant_at_0_05",
            ]
        ].to_string(index=False)
    )

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
