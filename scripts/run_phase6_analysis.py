
"""Phase 6: Experimental analysis for symbolic equation discovery.

Generates:
- Comparison tables
- R² versus expression tree complexity plots
- Paired statistical comparisons
- P1-P5 implementation evidence table
- A Markdown analysis report

This script analyzes existing experimental records.
It does not run new experiments.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, PermutationMethod


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

OUTPUT = RESULTS / "phase6_analysis"
TABLES = OUTPUT / "tables"
PLOTS = OUTPUT / "plots"

TABLES.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)


EXPERIMENTS = {
    "Historical ablation (pre-Pi)": {
        "file": "ablation_feynman_repeated.csv",
        "test_r2": "test_r2",
        "test_nrmse": "test_nrmse",
        "groups": ["method"],
        "pairing": ["dataset", "seed"],
    },
    "Historical noise (pre-Pi)": {
        "file": "noise_feynman_repeated_v2.csv",
        "test_r2": "test_r2_clean",
        "test_nrmse": "test_nrmse_clean",
        "groups": ["method", "noise_level"],
        "pairing": ["dataset", "seed", "noise_level"],
    },
    "Pi-enabled focused experiment": {
        "file": "pi_feynman_II_3_24.csv",
        "test_r2": "test_r2_clean",
        "test_nrmse": "test_nrmse_clean",
        "groups": ["method", "noise_level"],
        "pairing": ["seed", "noise_level"],
    },
}


# ============================================================
# 2. LOAD AND VALIDATE EXPERIMENT DATA
# ============================================================

def load_experiment(config):
    """Load successful experiment records and validate columns."""

    path = RESULTS / config["file"]

    if not path.exists():
        raise FileNotFoundError(
            f"Missing experiment file: {path}"
        )

    df = pd.read_csv(path)

    if "status" not in df.columns:
        raise ValueError(
            f"{config['file']} has no status column."
        )

    df = df[df["status"] == "success"].copy()

    required = [
        "method",
        "seed",
        "tree_size",
        "tree_depth",
        "runtime_seconds",
        config["test_r2"],
        config["test_nrmse"],
    ]

    required += config["groups"]
    required += config["pairing"]

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"{config['file']} is missing columns: {missing}"
        )

    if df.empty:
        raise ValueError(
            f"No successful records found in {config['file']}."
        )

    df["experiment"] = config["file"]

    return df


# ============================================================
# 3. GENERATE COMPARISON TABLES
# ============================================================

def generate_comparison_tables():

    all_frames = []
    summary_frames = []

    for experiment_name, config in EXPERIMENTS.items():

        df = load_experiment(config)

        r2_col = config["test_r2"]
        nrmse_col = config["test_nrmse"]

        selected = df[
            config["groups"]
            + [
                r2_col,
                nrmse_col,
                "runtime_seconds",
                "tree_size",
                "tree_depth",
            ]
        ].copy()

        selected = selected.rename(
            columns={
                r2_col: "test_r2",
                nrmse_col: "test_nrmse",
            }
        )

        selected.insert(
            0,
            "experiment",
            experiment_name,
        )

        all_frames.append(selected)

        grouped = (
            df.groupby(config["groups"])[
                [
                    r2_col,
                    nrmse_col,
                    "runtime_seconds",
                    "tree_size",
                    "tree_depth",
                ]
            ]
            .agg(["mean", "std"])
        )

        grouped.columns = [
            f"{metric}_{stat}"
            for metric, stat in grouped.columns
        ]

        grouped = grouped.reset_index()

        grouped.insert(
            0,
            "experiment",
            experiment_name,
        )

        counts = (
            df.groupby(config["groups"])
            .size()
            .reset_index(name="run_count")
        )

        grouped = grouped.merge(
            counts,
            on=config["groups"],
        )

        summary_frames.append(grouped)

    all_records = pd.concat(
        all_frames,
        ignore_index=True,
    )

    summaries = pd.concat(
        summary_frames,
        ignore_index=True,
    )

    all_records.to_csv(
        TABLES / "all_experiment_records_for_analysis.csv",
        index=False,
    )

    summaries.to_csv(
        TABLES / "comparison_summary.csv",
        index=False,
    )

    print("Comparison tables generated.")

    return summaries


# ============================================================
# 4. GENERATE R² VERSUS TREE COMPLEXITY PLOTS
# ============================================================

def generate_complexity_plots():

    for experiment_name, config in EXPERIMENTS.items():

        df = load_experiment(config)

        r2_col = config["test_r2"]

        fig, ax = plt.subplots(figsize=(9, 6))

        for method, group in df.groupby("method"):

            ax.scatter(
                group["tree_size"],
                group[r2_col],
                label=method,
                alpha=0.75,
                s=55,
            )

        ax.set_title(
            f"Test R² versus Tree Complexity\n{experiment_name}"
        )

        ax.set_xlabel(
            "Expression Tree Size (Number of Nodes)"
        )

        ax.set_ylabel("Test R²")

        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()

        filename = (
            experiment_name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
            + "_r2_vs_tree_complexity.png"
        )

        fig.savefig(
            PLOTS / filename,
            dpi=300,
        )

        plt.close(fig)

        print(f"Plot created: {filename}")


# ============================================================
# 5. PAIRED STATISTICAL ANALYSIS
# ============================================================

def run_statistical_analysis():
    """Run separate paired permutation-based Wilcoxon tests."""

    results = []

    permutation_method = PermutationMethod(
        n_resamples=100_000,
        random_state=42,
    )

    for experiment_name, config in EXPERIMENTS.items():

        df = load_experiment(config)
        nrmse_col = config["test_nrmse"]

        # Analyze each noise level separately.
        if "noise_level" in df.columns:
            noise_levels = sorted(
                df["noise_level"].dropna().unique()
            )
        else:
            noise_levels = [None]

        for noise_level in noise_levels:

            subset = df.copy()

            if noise_level is not None:
                subset = subset[
                    subset["noise_level"] == noise_level
                ]

            full = subset[
                subset["method"] == "Full VRC-GP"
            ].copy()

            standard = subset[
                subset["method"] == "Standard GP"
            ].copy()

            keys = [
                key
                for key in config["pairing"]
                if key != "noise_level"
            ]

            full = full[
                keys + [nrmse_col]
            ].rename(
                columns={nrmse_col: "full_vrc_gp"}
            )

            standard = standard[
                keys + [nrmse_col]
            ].rename(
                columns={nrmse_col: "standard_gp"}
            )

            # Ensure that each experimental run has one
            # corresponding record for each method.
            if full.duplicated(subset=keys).any():
                raise ValueError(
                    f"Duplicate Full VRC-GP pairing keys in "
                    f"{experiment_name}, noise={noise_level}."
                )

            if standard.duplicated(subset=keys).any():
                raise ValueError(
                    f"Duplicate Standard GP pairing keys in "
                    f"{experiment_name}, noise={noise_level}."
                )

            paired = full.merge(
                standard,
                on=keys,
                how="inner",
                validate="one_to_one",
            )

            if len(paired) < 2:
                print(
                    "Insufficient paired records:",
                    experiment_name,
                    noise_level,
                )
                continue

            differences = (
                paired["full_vrc_gp"]
                - paired["standard_gp"]
            )

            # Do not run a signed-rank test if every difference
            # is zero; the statistic is not informative.
            if np.allclose(differences.to_numpy(), 0.0):
                print(
                    "All paired differences are zero:",
                    experiment_name,
                    noise_level,
                )
                continue

            test = wilcoxon(
                differences,
                alternative="two-sided",
                zero_method="wilcox",
                method=permutation_method, # type: ignore
            )

            statistic = float(test.statistic) # type: ignore
            p_value = float(test.pvalue) # type: ignore

            results.append({
                "experiment": experiment_name,
                "noise_level": noise_level,
                "paired_runs": len(paired),

                "mean_full_vrc_gp_nrmse": (
                    paired["full_vrc_gp"].mean()
                ),

                "mean_standard_gp_nrmse": (
                    paired["standard_gp"].mean()
                ),

                "mean_paired_difference_full_minus_standard": (
                    differences.mean()
                ),

                "median_paired_difference": (
                    differences.median()
                ),

                "wilcoxon_statistic": statistic,
                "statistical_test": (
                    "Permutation-based Wilcoxon signed-rank"
                ),
                "alternative": "two-sided",
                "zero_method": "wilcox",
                "permutation_resamples": 100_000,
                "random_seed": 42,
                "p_value": p_value,
                "significance_at_0_05": p_value < 0.05,
            })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        TABLES / "statistical_comparison.csv",
        index=False,
    )

    print(
        "\nSeparate permutation-based statistical comparisons:"
    )

    if not result_df.empty:
        print(result_df.to_string(index=False))
    else:
        print("No statistical comparisons were generated.")

    return result_df


# ============================================================
# 6. P1-P5 IMPLEMENTATION EVIDENCE
# ============================================================

def generate_prisma_evidence():

    rows = [
        {
            "property": "P1",
            "target": "Derivative-free structure search",
            "implementation_evidence": (
                "Custom genetic programming with population "
                "initialization, tournament selection, subtree "
                "mutation, subtree crossover and elitism. "
                "Expression structures are searched without "
                "gradient-based optimization."
            ),
            "project_evidence": (
                "src/vrc_gp/gp/algorithm.py, operators.py, "
                "selection.py and initialization.py; "
                "integrated GP test in tests/test_core.py."
            ),
            "assessment": "Implemented; integration-tested",
            "qualification": (
                "The integrated GP workflow passes its automated "
                "test. Mutation and crossover do not yet have "
                "separate dedicated unit tests."
            ),
        },
        {
            "property": "P2",
            "target": "Complexity-aware objective",
            "implementation_evidence": (
                "Fitness combines normalized RMSE with a weighted "
                "expression-tree size penalty."
            ),
            "project_evidence": (
                "src/vrc_gp/gp/fitness.py; "
                "test_simpler_equivalent_expression_has_lower_fitness "
                "in tests/test_core.py; historical No Complexity ablation."
            ),
            "assessment": "Implemented; directly tested",
            "qualification": (
                "The automated test verifies that a simpler equivalent "
                "expression receives lower fitness. The ablation "
                "provides additional experimental evidence."
            ),
        },
        {
            "property": "P3",
            "target": "Validity repair",
            "implementation_evidence": (
                "Repair handles non-finite constants, invalid variable "
                "indices, unsafe division denominators, excessive tree "
                "depth and unsupported node types."
            ),
            "project_evidence": (
                "src/vrc_gp/expression/repair.py; "
                "test_division_by_zero_is_repaired; "
                "test_invalid_variable_is_repaired; "
                "historical No Repair ablation."
            ),
            "assessment": "Implemented; partially tested",
            "qualification": (
                "Automated tests cover division-by-zero and invalid "
                "variable repair. Other repair cases are not independently "
                "tested. Sample-based denominator checks do not guarantee "
                "validity for every possible unseen input."
            ),
        },
        {
            "property": "P4",
            "target": "Numerical constant optimization",
            "implementation_evidence": (
                "Numerical constants are optimized using the "
                "derivative-free Nelder-Mead method while preserving "
                "expression-tree structure."
            ),
            "project_evidence": (
                "src/vrc_gp/gp/constant_optimization.py; "
                "test_constant_moves_toward_target in tests/test_core.py; "
                "historical No Constant Optimization ablation."
            ),
            "assessment": "Implemented; directly tested",
            "qualification": (
                "The automated test verifies improvement on a simple "
                "linear equation. Fixed mathematical terminals such "
                "as Pi are not optimized as free numerical constants."
            ),
        },
        {
            "property": "P5",
            "target": "Core algorithm implemented from scratch",
            "implementation_evidence": (
                "Custom expression nodes, tree operations, evaluation, "
                "population initialization, selection, genetic operators, "
                "fitness, repair and GP orchestration are implemented "
                "in the project source."
            ),
            "project_evidence": (
                "src/vrc_gp/expression/ and src/vrc_gp/gp/; "
                "tests/test_core.py; eight automated tests passed."
            ),
            "assessment": "Implemented; core workflow tested",
            "qualification": (
                "NumPy and SciPy provide numerical and optimization "
                "support. The core symbolic-expression and genetic "
                "programming workflow is custom implemented. Eight "
                "passing tests do not establish exhaustive test coverage."
            ),
        },
    ]

    df = pd.DataFrame(rows)

    output_path = TABLES / "prisma_p1_p5_evidence.csv"

    df.to_csv(
        output_path,
        index=False,
    )

    print("\nP1-P5 implementation evidence:")
    print(df.to_string(index=False))

    print(f"\nP1-P5 evidence table saved: {output_path}")

    return df


# ============================================================
# 7. GENERATE MARKDOWN ANALYSIS REPORT
# ============================================================

def generate_report(summaries, statistics, prisma):

    report_path = OUTPUT / "PHASE6_ANALYSIS_REPORT.md"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        # ----------------------------------------------------
        # Overview
        # ----------------------------------------------------

        f.write(
            "# Phase 6 — Experimental Analysis\n\n"
        )

        f.write("## 1. Analysis overview\n\n")

        f.write(
            "This phase analyzes existing experimental records. "
            "No new experiments are run by this script.\n\n"
        )

        # ----------------------------------------------------
        # Comparison tables
        # ----------------------------------------------------

        f.write("## 2. Comparison tables\n\n")

        f.write(
            "The complete comparison table is available in "
            "`tables/comparison_summary.csv`.\n\n"
        )

        f.write(
            summaries.to_markdown(
                index=False,
                floatfmt=".6f",
            )
        )

        f.write("\n\n")

        # ----------------------------------------------------
        # Complexity plots
        # ----------------------------------------------------

        f.write(
            "## 3. R² versus tree complexity\n\n"
        )

        f.write(
            "Plots are saved in the `plots/` directory. "
            "Each point represents an experimental run. "
            "The horizontal axis is expression tree size "
            "(number of nodes), and the vertical axis is test R². "
            "These plots show associations, not causation.\n\n"
        )

        # ----------------------------------------------------
        # Statistical results
        # ----------------------------------------------------

        f.write("## 4. Statistical analysis\n\n")

        f.write(
            "Paired two-sided permutation-based Wilcoxon "
            "signed-rank tests compare Full VRC-GP and Standard "
            "GP using matched experimental records. The tests "
            "use 100,000 permutation resamples, random seed 42, "
            "and the Wilcoxon zero_method='wilcox' convention. "
            "Negative mean paired differences indicate lower "
            "NRMSE for Full VRC-GP.\n\n"
        )

        f.write(
            "For historical noise and Pi-enabled experiments, "
            "statistical tests are conducted separately at each "
            "noise level rather than pooling observations across "
            "noise conditions. The permutation p-values are "
            "Monte Carlo estimates based on the specified "
            "resampling procedure.\n\n"
        )

        if not statistics.empty:

            f.write(
                statistics.to_markdown(
                    index=False,
                    floatfmt=".6f",
                )
            )

            f.write("\n\n")

        else:
            f.write(
                "No valid paired statistical comparisons were "
                "available for reporting.\n\n"
            )

        # ----------------------------------------------------
        # Interpretation
        # ----------------------------------------------------

        f.write("### Interpretation\n\n")

        f.write(
            "- Historical ablation: Full VRC-GP has lower mean "
            "NRMSE than Standard GP, but the paired comparison "
            "does not establish statistical significance.\n"
        )

        f.write(
            "- Historical noise: Full VRC-GP has lower mean "
            "NRMSE at all three noise levels. None of the "
            "separate permutation-based Wilcoxon tests reaches "
            "the 0.05 significance threshold.\n"
        )

        f.write(
            "- Pi-enabled experiment: Standard GP has lower mean "
            "NRMSE at all three noise levels. Each comparison "
            "contains only three paired runs, so the results "
            "are descriptive and statistically underpowered.\n\n"
        )

        f.write(
            "All statistical tests are exploratory. Failure to "
            "reach statistical significance does not prove that "
            "the methods are equivalent. The results do not "
            "establish general superiority of either method.\n\n"
        )

        # ----------------------------------------------------
        # P1-P5 evidence
        # ----------------------------------------------------

        f.write(
            "## 5. P1-P5 evidence assessment\n\n"
        )

        f.write(
            prisma[
                [
                    "property",
                    "target",
                    "assessment",
                    "qualification",
                ]
            ].to_markdown(index=False)
        )

        f.write("\n\n")

        f.write(
            "The P1-P5 assessment is based on inspection of the "
            "project source modules and the eight automated tests "
            "in tests/test_core.py. The tests provide evidence for "
            "selected behaviors, but do not establish exhaustive "
            "coverage of every implementation branch. In particular, "
            "the integrated GP test verifies that the algorithm "
            "produces a valid finite expression under the test "
            "conditions; it does not establish successful recovery "
            "of the ground-truth equation. Implementation evidence "
            "also does not by itself demonstrate predictive improvement.\n\n"
        )

        # ----------------------------------------------------
        # Limitations
        # ----------------------------------------------------

        f.write("## 6. Limitations\n\n")

        f.write(
            "- Only the selected Feynman equations are analyzed.\n"
            "- Historical experiments use the pre-Pi grammar.\n"
            "- The Pi-enabled experiment covers one equation and "
            "three seeds per noise level.\n"
            "- Statistical tests have limited power, particularly "
            "for the Pi-enabled experiment.\n"
            "- Multiple comparisons have not been adjusted for.\n"
            "- R²-complexity plots show association, not causation.\n"
            "- Automated tests cover selected behaviors and do not "
            "represent exhaustive software verification.\n"
        )

    print(f"\nReport created: {report_path}")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("Starting Phase 6 analysis...")

    summaries = generate_comparison_tables()

    generate_complexity_plots()

    statistics = run_statistical_analysis()

    prisma = generate_prisma_evidence()

    generate_report(
        summaries,
        statistics,
        prisma,
    )

    print("\nPhase 6 analysis completed.")

    print("Output directory:", OUTPUT)


if __name__ == "__main__":
    main()
