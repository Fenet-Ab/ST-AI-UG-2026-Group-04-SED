"""Step 9: Unified statistical analysis, tables, Pareto plots, and Big-O fitting.

Supports both complete 5-method benchmark runs and partial live runs (strictly
pairing only complete (benchmark, equation, noise_sigma, seed) blocks across
compared methods and transparently reporting excluded incomplete blocks).

Outputs written to --output-dir:
  - main_table.csv                         (recovery %, NMSE, NRMSE, node count, mean ± std)
  - pairwise_wilcoxon_holm.csv             (all C(K,2) pairs per metric with Holm correction)
  - win_tie_loss_long.csv                  (long-form Win/Tie/Loss table)
  - win_tie_loss_matrix_<metric>.csv       (square W/T/L matrix per metric)
  - ablation_table_4row.csv                (4-row ablation table)
  - ablation_pairwise_wilcoxon_holm.csv    (4-way ablation paired Wilcoxon + Holm)
  - big_o_fit.csv / big_o_fit.json         (per-generation time vs theoretical Big-O fits)
  - pareto_nmse_vs_nodes.png               (accuracy vs complexity Pareto plot)
  - pareto_nrmse_vs_runtime.png            (accuracy vs runtime Pareto plot)
  - pareto_ablation_nmse_vs_nodes.png      (ablation Pareto plot)
  - big_o_scaling.png                      (measured vs theoretical Big-O scaling plots)
  - STEP9_VERIFICATION.json                (automated pairing, Holm & raw-data audit)
  - STEP9_ANALYSIS_REPORT.md               (Markdown summary report)
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import PermutationMethod, rankdata, wilcoxon


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PAIRING_KEYS = ["benchmark", "equation", "noise_sigma", "seed"]
ABLATION_PAIRING_KEYS = ["dataset", "seed"]

PREFERRED_METHOD_ORDER = [
    "Full VRC-GP",
    "Parsimony Pressure GP",
    "Standard GP",
    "gplearn",
    "PySR",
]

PREFERRED_ABLATION_ORDER = [
    "Vanilla GP",
    "GP + Repair",
    "GP + Complexity",
    "Full VRC-GP",
]

# Lower is better for all benchmark comparison metrics.
DEFAULT_METRICS = [
    "test_nmse",
    "test_nrmse",
    "node_count",
    "tree_depth",
    "runtime_seconds",
]

ABLATION_METRICS = [
    "test_nmse",
    "test_nrmse",
    "node_count",
    "tree_depth",
]

RANDOM_SEED = 42


# ---------------------------------------------------------------------
# Statistical helpers (adapted from analyze_stage5_statistics.py)
# ---------------------------------------------------------------------

def holm_correction(p_values) -> np.ndarray:
    """Compute step-down Holm-adjusted p-values for a comparison family."""
    p_values = np.asarray(p_values, dtype=float)
    count = len(p_values)
    if count == 0:
        return np.array([], dtype=float)
    if not np.isfinite(p_values).all():
        raise ValueError("Non-finite p-values supplied to Holm correction.")
    if np.any((p_values < 0.0) | (p_values > 1.0)):
        raise ValueError("P-values must lie in [0, 1].")

    order = np.argsort(p_values)
    adjusted = np.empty(count, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        corrected = (count - rank) * p_values[idx]
        running_max = max(running_max, corrected)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def _wilcoxon_test(
    differences: np.ndarray,
    tie_tol: float,
    n_resamples: int,
    random_seed: int,
) -> tuple[float, float, float, str]:
    """Run two-sided Wilcoxon signed-rank test + rank-biserial effect size.

    Convention (matching Stage 5):
      - Negative rank-biserial effect => method_a < method_b (method_a better).
      - Positive rank-biserial effect => method_a > method_b (method_a worse).
    """
    nonzero = differences[np.abs(differences) > tie_tol]
    if len(nonzero) == 0:
        return 0.0, 1.0, 0.0, "All paired differences within tie tolerance."

    # Use permutation method for smaller samples (exact match with Stage 5),
    # and asymptotic normal approximation when n_nonzero is large for speed.
    if n_resamples > 0 and len(nonzero) <= 500:
        perm_method = PermutationMethod(
            n_resamples=n_resamples,
            random_state=random_seed,
        )
        res = wilcoxon(
            nonzero,
            alternative="two-sided",
            zero_method="wilcox",
            method=perm_method,
        )
        note = f"Permutation Wilcoxon (n_resamples={n_resamples})"
    else:
        res = wilcoxon(
            nonzero,
            alternative="two-sided",
            zero_method="wilcox",
            method="approx" if len(nonzero) > 25 else "exact",
        )
        note = (
            "Asymptotic Wilcoxon (normal approximation)"
            if len(nonzero) > 25
            else "Exact Wilcoxon"
        )

    ranks = rankdata(np.abs(nonzero))
    pos_sum = float(ranks[nonzero > 0].sum())
    neg_sum = float(ranks[nonzero < 0].sum())
    total = pos_sum + neg_sum
    effect = (pos_sum - neg_sum) / total if total > 0 else 0.0

    return float(res.statistic), float(res.pvalue), float(effect), note


# ---------------------------------------------------------------------
# Loading and normalization
# ---------------------------------------------------------------------

def resolve_path(path_str: str | None) -> Path | None:
    if path_str is None:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def normalize_benchmark_df(df: pd.DataFrame, recovery_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Normalize column names and derive test_nmse = test_nrmse**2 when absent."""
    out = df.copy()

    # Keep only successful runs for metric comparison; record excluded counts separately.
    if "status" in out.columns:
        out = out[out["status"] == "success"].copy()

    if "node_count" not in out.columns:
        if "complexity" in out.columns:
            out["node_count"] = out["complexity"]
        elif "tree_size" in out.columns:
            out["node_count"] = out["tree_size"]
    else:
        # Fill occasional missing node_count from complexity if present.
        if "complexity" in out.columns:
            out["node_count"] = out["node_count"].fillna(out["complexity"])

    if "noise_sigma" in out.columns:
        out["noise_sigma"] = pd.to_numeric(out["noise_sigma"], errors="coerce").round(12)

    if "seed" in out.columns:
        out["seed"] = pd.to_numeric(out["seed"], errors="coerce").astype(int)

    for col in ["test_nrmse", "test_nmse", "node_count", "tree_depth", "runtime_seconds", "total_evaluations", "within_budget"]:
        if col in out.columns:
            if col == "within_budget":
                out[col] = out[col].map(
                    lambda v: True if str(v).strip().lower() == "true"
                    else (False if str(v).strip().lower() == "false" else np.nan)
                )
            else:
                out[col] = pd.to_numeric(out[col], errors="coerce")

    if "test_nmse" not in out.columns and "test_nrmse" in out.columns:
        # Mathematically: NMSE = MSE / Var(y) = (RMSE / Std(y))^2 = NRMSE^2.
        out["test_nmse"] = out["test_nrmse"] ** 2

    # Merge symbolic recovery flags strictly on unique run key if provided.
    if recovery_df is not None:
        rec = recovery_df.copy()
        if "status" in rec.columns:
            rec = rec[rec["status"] == "success"].copy()
        if "noise_sigma" in rec.columns:
            rec["noise_sigma"] = pd.to_numeric(rec["noise_sigma"], errors="coerce").round(12)
        if "seed" in rec.columns:
            rec["seed"] = pd.to_numeric(rec["seed"], errors="coerce").astype(int)
        merge_keys = [k for k in PAIRING_KEYS + ["method"] if k in out.columns and k in rec.columns]
        rec_cols = [c for c in ["exact_symbolic", "equivalent_1e-6", "equivalent_1e-3", "equivalence_nrmse"] if c in rec.columns]
        if rec_cols:
            rec_slim = rec[merge_keys + rec_cols].drop_duplicates(subset=merge_keys)
            for c in ["exact_symbolic", "equivalent_1e-6", "equivalent_1e-3"]:
                if c in rec_slim.columns:
                    rec_slim[c] = rec_slim[c].map(
                        lambda v: True if str(v).strip().lower() == "true"
                        else (False if str(v).strip().lower() == "false" else np.nan)
                    )
            out = out.merge(rec_slim, on=merge_keys, how="left", validate="one_to_one")

    return out


def order_methods(present: list[str], preferred: list[str]) -> list[str]:
    ordered = [m for m in preferred if m in present]
    extras = sorted(m for m in present if m not in ordered)
    return ordered + extras


def filter_complete_blocks(
    df: pd.DataFrame,
    pairing_keys: list[str],
    methods: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Keep only rows whose pairing key has ALL specified methods exactly once."""
    dup_mask = df.duplicated(subset=pairing_keys + ["method"], keep=False)
    n_duplicates = int(dup_mask.sum())
    if n_duplicates > 0:
        raise ValueError(
            f"Found {n_duplicates} duplicate records for keys {pairing_keys + ['method']}."
        )

    all_blocks = df[pairing_keys].drop_duplicates()
    n_total_blocks = len(all_blocks)
    counts = df.groupby(pairing_keys)["method"].nunique()
    complete_idx = counts[counts == len(methods)].index
    if len(complete_idx) == 0:
        raise ValueError(
            f"Zero complete blocks shared by all methods {methods} on keys {pairing_keys}."
        )

    complete_keys_df = complete_idx.to_frame(index=False)
    paired_df = df.merge(complete_keys_df, on=pairing_keys, how="inner")
    n_complete = len(complete_idx)
    info = {
        "pairing_keys": pairing_keys,
        "methods": methods,
        "total_distinct_blocks": int(n_total_blocks),
        "complete_paired_blocks": int(n_complete),
        "excluded_incomplete_blocks": int(n_total_blocks - n_complete),
        "duplicate_records": n_duplicates,
        "paired_total_rows": int(len(paired_df)),
        "expected_paired_rows": int(n_complete * len(methods)),
    }
    assert info["paired_total_rows"] == info["expected_paired_rows"], (
        "Complete-block filtering invariant violated."
    )
    return paired_df, info


# ---------------------------------------------------------------------
# Tables: main table, pairwise Wilcoxon + Holm, W/T/L
# ---------------------------------------------------------------------

def fmt_mean_std(mean: float | None, std: float | None, fmt: str = ".4f") -> str:
    if mean is None or not np.isfinite(mean):
        return "N/A"
    if std is None or not np.isfinite(std):
        return f"{mean:{fmt}}"
    return f"{mean:{fmt}} ± {std:{fmt}}"


def build_main_table(
    paired_df: pd.DataFrame,
    methods: list[str],
    all_success_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build main comparison table (recovery %, NMSE, NRMSE, node count as mean ± std)."""
    rows = []
    for method in methods:
        sub = paired_df[paired_df["method"] == method]
        n = len(sub)
        n_all = int((all_success_df["method"] == method).sum()) if all_success_df is not None else n

        exact_pct = (
            float(sub["exact_symbolic"].astype(float).mean() * 100.0)
            if "exact_symbolic" in sub.columns and sub["exact_symbolic"].notna().any()
            else np.nan
        )
        num_pct = (
            float(sub["equivalent_1e-6"].astype(float).mean() * 100.0)
            if "equivalent_1e-6" in sub.columns and sub["equivalent_1e-6"].notna().any()
            else np.nan
        )

        def stats(col: str):
            if col not in sub.columns:
                return np.nan, np.nan, np.nan
            vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                return np.nan, np.nan, np.nan
            return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, float(np.median(vals))

        nmse_m, nmse_s, nmse_med = stats("test_nmse")
        nrmse_m, nrmse_s, nrmse_med = stats("test_nrmse")
        node_m, node_s, node_med = stats("node_count")
        depth_m, depth_s, depth_med = stats("tree_depth")
        rt_m, rt_s, rt_med = stats("runtime_seconds")
        ev_m, ev_s, _ = stats("total_evaluations")

        within_pct = (
            float(sub["within_budget"].astype(float).mean() * 100.0)
            if "within_budget" in sub.columns and sub["within_budget"].notna().any()
            else np.nan
        )

        rows.append({
            "method": method,
            "n_paired_runs": n,
            "n_all_success_runs": n_all,
            "exact_recovery_pct": exact_pct,
            "numerical_recovery_1e6_pct": num_pct,
            "test_nmse_mean": nmse_m,
            "test_nmse_std": nmse_s,
            "test_nmse_median": nmse_med,
            "test_nmse_mean_std": fmt_mean_std(nmse_m, nmse_s, ".4f"),
            "test_nrmse_mean": nrmse_m,
            "test_nrmse_std": nrmse_s,
            "test_nrmse_median": nrmse_med,
            "test_nrmse_mean_std": fmt_mean_std(nrmse_m, nrmse_s, ".4f"),
            "node_count_mean": node_m,
            "node_count_std": node_s,
            "node_count_median": node_med,
            "node_count_mean_std": fmt_mean_std(node_m, node_s, ".2f"),
            "tree_depth_mean": depth_m,
            "tree_depth_std": depth_s,
            "tree_depth_median": depth_med,
            "tree_depth_mean_std": fmt_mean_std(depth_m, depth_s, ".2f"),
            "runtime_seconds_mean": rt_m,
            "runtime_seconds_std": rt_s,
            "runtime_seconds_mean_std": fmt_mean_std(rt_m, rt_s, ".3f"),
            "mean_evaluations": ev_m,
            "std_evaluations": ev_s,
            "within_budget_pct": within_pct,
        })
    return pd.DataFrame(rows)


def build_pairwise_and_wtl(
    paired_df: pd.DataFrame,
    methods: list[str],
    metrics: list[str],
    pairing_keys: list[str],
    tie_tol: float,
    alpha: float,
    n_resamples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run paired Wilcoxon + Holm across all C(K,2) method pairs per metric."""
    available_metrics = [
        m for m in metrics
        if m in paired_df.columns and paired_df[m].notna().all()
        and np.isfinite(paired_df[m].to_numpy(dtype=float)).all()
    ]
    pairs = list(combinations(methods, 2))
    all_tests = []
    wtl_long = []
    wtl_matrices: dict[str, pd.DataFrame] = {}

    for metric in available_metrics:
        family_results = []
        matrix = pd.DataFrame(index=methods, columns=methods, dtype=object)
        for m in methods:
            matrix.loc[m, m] = "-"

        for method_a, method_b in pairs:
            a = paired_df[paired_df["method"] == method_a][pairing_keys + [metric]].rename(
                columns={metric: "value_a"}
            )
            b = paired_df[paired_df["method"] == method_b][pairing_keys + [metric]].rename(
                columns={metric: "value_b"}
            )
            merged = a.merge(b, on=pairing_keys, how="inner", validate="one_to_one")
            diffs = (
                merged["value_a"].to_numpy(dtype=float)
                - merged["value_b"].to_numpy(dtype=float)
            )
            wins_a = int(np.sum(diffs < -tie_tol))
            wins_b = int(np.sum(diffs > tie_tol))
            ties = int(np.sum(np.abs(diffs) <= tie_tol))
            assert wins_a + ties + wins_b == len(merged)

            stat, p_val, effect, note = _wilcoxon_test(
                diffs, tie_tol=tie_tol, n_resamples=n_resamples, random_seed=RANDOM_SEED
            )

            row = {
                "metric": metric,
                "method_a": method_a,
                "method_b": method_b,
                "family_size": len(pairs),
                "paired_runs": len(merged),
                "method_a_mean": float(merged["value_a"].mean()),
                "method_b_mean": float(merged["value_b"].mean()),
                "mean_diff_a_minus_b": float(np.mean(diffs)),
                "median_diff_a_minus_b": float(np.median(diffs)),
                "wins_a": wins_a,
                "ties": ties,
                "losses_a": wins_b,
                "wilcoxon_statistic": stat,
                "rank_biserial_effect": effect,
                "p_value": p_val,
                "test_method": note,
            }
            family_results.append(row)

            wtl_long.append({
                "metric": metric,
                "method_a": method_a,
                "method_b": method_b,
                "paired_runs": len(merged),
                "wins": wins_a,
                "ties": ties,
                "losses": wins_b,
                "wtl": f"{wins_a}/{ties}/{wins_b}",
            })
            matrix.loc[method_a, method_b] = f"{wins_a}/{ties}/{wins_b}"
            matrix.loc[method_b, method_a] = f"{wins_b}/{ties}/{wins_a}"

        # Holm correction applied strictly across all C(K,2) pairs in this metric family.
        adjusted = holm_correction([r["p_value"] for r in family_results])
        for row, adj_p in zip(family_results, adjusted):
            row["holm_adjusted_p"] = float(adj_p)
            row["significant"] = bool(adj_p < alpha)
            all_tests.append(row)

        wtl_matrices[metric] = matrix

    return pd.DataFrame(all_tests), pd.DataFrame(wtl_long), wtl_matrices


def build_ablation_4row_table(
    ablation_path: Path,
    ablation_recovery_path: Path | None,
    tie_tol: float,
    alpha: float,
    n_resamples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build exact 4-row ablation table + paired Wilcoxon/Holm tests."""
    raw = pd.read_csv(ablation_path)
    raw = raw[raw["status"] == "success"].copy()

    if "node_count" not in raw.columns:
        raw["node_count"] = raw["tree_size"]
    if "test_nmse" not in raw.columns and "test_nrmse" in raw.columns:
        raw["test_nmse"] = raw["test_nrmse"] ** 2

    if ablation_recovery_path is not None and ablation_recovery_path.exists():
        rec = pd.read_csv(ablation_recovery_path)
        rec = rec[rec["status"] == "success"].copy()
        rec_cols = [c for c in ["exact_symbolic", "equivalent_1e-6", "equivalent_1e-3"] if c in rec.columns]
        if rec_cols:
            rec_slim = rec[ABLATION_PAIRING_KEYS + ["method"] + rec_cols].drop_duplicates(
                subset=ABLATION_PAIRING_KEYS + ["method"]
            )
            raw = raw.merge(
                rec_slim,
                on=ABLATION_PAIRING_KEYS + ["method"],
                how="left",
                validate="one_to_one",
            )

    methods = order_methods(sorted(raw["method"].unique().tolist()), PREFERRED_ABLATION_ORDER)
    paired_df, pairing_info = filter_complete_blocks(raw, ABLATION_PAIRING_KEYS, methods)

    rows = []
    for method in methods:
        sub = paired_df[paired_df["method"] == method]
        nmse_vals = sub["test_nmse"].astype(float)
        nrmse_vals = sub["test_nrmse"].astype(float)
        node_vals = sub["node_count"].astype(float)
        depth_vals = sub["tree_depth"].astype(float)

        rows.append({
            "method": method,
            "n_runs": len(sub),
            "exact_recovery_pct": (
                float(sub["exact_symbolic"].astype(float).mean() * 100.0)
                if "exact_symbolic" in sub.columns and sub["exact_symbolic"].notna().any()
                else np.nan
            ),
            "numerical_recovery_1e6_pct": (
                float(sub["equivalent_1e-6"].astype(float).mean() * 100.0)
                if "equivalent_1e-6" in sub.columns and sub["equivalent_1e-6"].notna().any()
                else np.nan
            ),
            "test_nmse_mean": float(nmse_vals.mean()),
            "test_nmse_std": float(nmse_vals.std(ddof=1)),
            "test_nmse_mean_std": fmt_mean_std(float(nmse_vals.mean()), float(nmse_vals.std(ddof=1)), ".4f"),
            "test_nrmse_mean": float(nrmse_vals.mean()),
            "test_nrmse_std": float(nrmse_vals.std(ddof=1)),
            "test_nrmse_mean_std": fmt_mean_std(float(nrmse_vals.mean()), float(nrmse_vals.std(ddof=1)), ".4f"),
            "node_count_mean": float(node_vals.mean()),
            "node_count_std": float(node_vals.std(ddof=1)),
            "node_count_mean_std": fmt_mean_std(float(node_vals.mean()), float(node_vals.std(ddof=1)), ".2f"),
            "tree_depth_mean": float(depth_vals.mean()),
            "tree_depth_std": float(depth_vals.std(ddof=1)),
            "tree_depth_mean_std": fmt_mean_std(float(depth_vals.mean()), float(depth_vals.std(ddof=1)), ".2f"),
            "invalid_rate_before_pct": (
                float(pd.to_numeric(sub["invalid_rate_before_pct"], errors="coerce").mean())
                if "invalid_rate_before_pct" in sub.columns
                else np.nan
            ),
            "invalid_rate_after_pct": (
                float(pd.to_numeric(sub["invalid_rate_after_pct"], errors="coerce").mean())
                if "invalid_rate_after_pct" in sub.columns
                else np.nan
            ),
            "repair_success_rate_pct": (
                float(pd.to_numeric(sub["repair_success_rate_pct"], errors="coerce").mean())
                if "repair_success_rate_pct" in sub.columns
                else np.nan
            ),
        })

    table_df = pd.DataFrame(rows)
    ab_tests, _, _ = build_pairwise_and_wtl(
        paired_df=paired_df,
        methods=methods,
        metrics=ABLATION_METRICS,
        pairing_keys=ABLATION_PAIRING_KEYS,
        tie_tol=tie_tol,
        alpha=alpha,
        n_resamples=n_resamples,
    )
    return table_df, ab_tests, pairing_info


# ---------------------------------------------------------------------
# Big-O per-generation timing fit
# ---------------------------------------------------------------------

def _ols_fit(X: np.ndarray, y: np.ndarray) -> dict:
    """Ordinary least squares fit with R^2 and RMSE."""
    X_design = np.column_stack([np.ones(len(X)), X])
    beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    y_hat = X_design @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    return {
        "intercept": float(beta[0]),
        "coefficients": [float(c) for c in beta[1:]],
        "r2": r2,
        "rmse": rmse,
    }


def fit_big_o(gen_paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit measured per-generation time against theoretical GP Big-O complexity.

    Theoretical per-generation cost for fixed population size P=30:
      - Evaluation: O(P * N * S)   (N = training samples, S = tree size)
      - Repair/validation/genetic ops: O(P * S)
      - Selection/bookkeeping: O(P)
    So T_gen ≈ c0 + c1 * (N * S) [pure eval] or c0 + c1 * (N * S) + c2 * S.
    We also fit the empirical power law log(T_gen) = a + alpha * log(N) + beta * log(S).
    """
    frames = []
    used_files = []
    for p in gen_paths:
        if not p.exists() or p.stat().st_size == 0:
            continue
        df = pd.read_csv(
            p,
            usecols=["method", "training_samples", "best_size", "best_depth", "time_seconds"],
        )
        if len(df) == 0:
            continue
        df["source_file"] = str(p)
        frames.append(df)
        used_files.append(str(p))

    if not frames:
        return pd.DataFrame(), pd.DataFrame(), {"status": "no_data"}

    all_gen = pd.concat(frames, ignore_index=True)
    for col in ["training_samples", "best_size", "best_depth", "time_seconds"]:
        all_gen[col] = pd.to_numeric(all_gen[col], errors="coerce")
    all_gen = all_gen.dropna(subset=["training_samples", "best_size", "time_seconds"])
    all_gen = all_gen[(all_gen["training_samples"] > 0) & (all_gen["best_size"] > 0) & (all_gen["time_seconds"] > 0)]

    N = all_gen["training_samples"].to_numpy(dtype=float)
    S = all_gen["best_size"].to_numpy(dtype=float)
    NS = N * S
    T = all_gen["time_seconds"].to_numpy(dtype=float)

    n_unique_N = int(all_gen["training_samples"].nunique())
    n_unique_S = int(all_gen["best_size"].nunique())

    # 1. Pure O(N * S) linear fit (overall + binned mean fit to suppress run noise).
    lin_ns = _ols_fit(NS.reshape(-1, 1), T)
    # 2. Combined O(N * S + S) linear fit (eval + repair/validation overhead).
    lin_ns_s = _ols_fit(np.column_stack([NS, S]), T)

    # Binned means by (method, N, S) for clean visualization and signal-level R^2.
    binned = (
        all_gen.groupby(["method", "training_samples", "best_size"], as_index=False)
        .agg(
            n_obs=("time_seconds", "count"),
            mean_time_s=("time_seconds", "mean"),
            median_time_s=("time_seconds", "median"),
            std_time_s=("time_seconds", "std"),
        )
    )
    binned_overall = (
        all_gen.groupby(["training_samples", "best_size"], as_index=False)
        .agg(
            n_obs=("time_seconds", "count"),
            mean_time_s=("time_seconds", "mean"),
        )
    )
    binned_overall["NS"] = binned_overall["training_samples"] * binned_overall["best_size"]
    lin_binned = _ols_fit(
        binned_overall["NS"].to_numpy(dtype=float).reshape(-1, 1),
        binned_overall["mean_time_s"].to_numpy(dtype=float),
    )

    # 3. Empirical log-log scaling exponents vs theoretical (alpha=1, beta=1).
    log_T = np.log(T)
    if n_unique_N >= 2 and n_unique_S >= 2:
        log_fit = _ols_fit(np.column_stack([np.log(N), np.log(S)]), log_T)
        alpha_N, beta_S = log_fit["coefficients"]
        log_model_desc = "log(T) = a + alpha*log(N) + beta*log(S)"
        log_r2 = log_fit["r2"]
    elif n_unique_S >= 2:
        log_fit = _ols_fit(np.log(S).reshape(-1, 1), log_T)
        alpha_N, beta_S = float("nan"), log_fit["coefficients"][0]
        log_model_desc = "log(T) = a + beta*log(S) [N constant]"
        log_r2 = log_fit["r2"]
    else:
        alpha_N, beta_S, log_r2 = float("nan"), float("nan"), float("nan")
        log_model_desc = "insufficient variation"

    fit_rows = [
        {
            "scope": "all_methods",
            "model": "T = c0 + c1*(N*S)",
            "n_observations": len(all_gen),
            "n_unique_N": n_unique_N,
            "n_unique_S": n_unique_S,
            "intercept": lin_ns["intercept"],
            "coef_NS": lin_ns["coefficients"][0],
            "coef_S": np.nan,
            "alpha_N": np.nan,
            "beta_S": np.nan,
            "r2": lin_ns["r2"],
            "rmse": lin_ns["rmse"],
        },
        {
            "scope": "all_methods_binned",
            "model": "mean_T(N,S) = c0 + c1*(N*S)",
            "n_observations": len(binned_overall),
            "n_unique_N": n_unique_N,
            "n_unique_S": n_unique_S,
            "intercept": lin_binned["intercept"],
            "coef_NS": lin_binned["coefficients"][0],
            "coef_S": np.nan,
            "alpha_N": np.nan,
            "beta_S": np.nan,
            "r2": lin_binned["r2"],
            "rmse": lin_binned["rmse"],
        },
        {
            "scope": "all_methods",
            "model": "T = c0 + c1*(N*S) + c2*S",
            "n_observations": len(all_gen),
            "n_unique_N": n_unique_N,
            "n_unique_S": n_unique_S,
            "intercept": lin_ns_s["intercept"],
            "coef_NS": lin_ns_s["coefficients"][0],
            "coef_S": lin_ns_s["coefficients"][1],
            "alpha_N": np.nan,
            "beta_S": np.nan,
            "r2": lin_ns_s["r2"],
            "rmse": lin_ns_s["rmse"],
        },
        {
            "scope": "all_methods_loglog",
            "model": log_model_desc,
            "n_observations": len(all_gen),
            "n_unique_N": n_unique_N,
            "n_unique_S": n_unique_S,
            "intercept": log_fit["intercept"] if np.isfinite(log_r2) else np.nan,
            "coef_NS": np.nan,
            "coef_S": np.nan,
            "alpha_N": alpha_N,
            "beta_S": beta_S,
            "r2": log_r2,
            "rmse": log_fit["rmse"] if np.isfinite(log_r2) else np.nan,
        },
    ]

    # Per-method linear O(N*S) fits.
    for method in order_methods(sorted(all_gen["method"].unique().tolist()), PREFERRED_METHOD_ORDER):
        sub = all_gen[all_gen["method"] == method]
        sub_ns = (sub["training_samples"] * sub["best_size"]).to_numpy(dtype=float).reshape(-1, 1)
        sub_t = sub["time_seconds"].to_numpy(dtype=float)
        fit_m = _ols_fit(sub_ns, sub_t)
        fit_rows.append({
            "scope": method,
            "model": "T = c0 + c1*(N*S)",
            "n_observations": len(sub),
            "n_unique_N": int(sub["training_samples"].nunique()),
            "n_unique_S": int(sub["best_size"].nunique()),
            "intercept": fit_m["intercept"],
            "coef_NS": fit_m["coefficients"][0],
            "coef_S": np.nan,
            "alpha_N": np.nan,
            "beta_S": np.nan,
            "r2": fit_m["r2"],
            "rmse": fit_m["rmse"],
        })

    fit_summary = {
        "status": "ok",
        "source_files": used_files,
        "total_generation_rows": int(len(all_gen)),
        "unique_N_values": sorted(int(v) for v in all_gen["training_samples"].unique()),
        "tree_size_range": [int(all_gen["best_size"].min()), int(all_gen["best_size"].max())],
        "linear_NS_fit": lin_ns,
        "linear_NS_binned_fit": lin_binned,
        "linear_NS_plus_S_fit": lin_ns_s,
        "loglog_exponents": {
            "model": log_model_desc,
            "alpha_N": None if not np.isfinite(alpha_N) else float(alpha_N),
            "beta_S": None if not np.isfinite(beta_S) else float(beta_S),
            "r2": None if not np.isfinite(log_r2) else float(log_r2),
        },
    }
    return pd.DataFrame(fit_rows), binned, fit_summary


# ---------------------------------------------------------------------
# Pareto frontier and plots
# ---------------------------------------------------------------------

def pareto_front_2d(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated points (minimizing both x and y)."""
    n = len(xs)
    is_front = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if xs[j] <= xs[i] and ys[j] <= ys[i] and (xs[j] < xs[i] or ys[j] < ys[i]):
                is_front[i] = False
                break
    return is_front


def plot_pareto(
    table_df: pd.DataFrame,
    x_mean: str,
    y_mean: str,
    x_label: str,
    y_label: str,
    title: str,
    out_path: Path,
    x_std: str | None = None,
    y_std: str | None = None,
):
    """Plot a 2D Pareto frontier (lower x and lower y are better)."""
    valid = table_df.dropna(subset=[x_mean, y_mean]).copy()
    if valid.empty:
        return

    xs = valid[x_mean].to_numpy(dtype=float)
    ys = valid[y_mean].to_numpy(dtype=float)
    front_mask = pareto_front_2d(xs, ys)

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    # Plot all points/error bars first so axes limits reflect full error-bar extents.
    for i, (_, row) in enumerate(valid.iterrows()):
        color = palette[i % len(palette)]
        x, y = float(row[x_mean]), float(row[y_mean])
        is_p = bool(front_mask[i])
        marker = "D" if is_p else "o"
        size = 110 if is_p else 75

        xerr = float(row[x_std]) if (x_std and pd.notna(row.get(x_std))) else None
        yerr = float(row[y_std]) if (y_std and pd.notna(row.get(y_std))) else None
        if xerr is not None:
            xerr = [[min(xerr, max(x, 0.0))], [xerr]]
        if yerr is not None:
            yerr = [[min(yerr, max(y, 0.0))], [yerr]]

        ax.errorbar(
            x, y,
            xerr=xerr, yerr=yerr,
            fmt="none", ecolor=color, alpha=0.35, capsize=3, elinewidth=1.2,
            zorder=2,
        )
        ax.scatter(
            x, y, s=size, color=color, marker=marker,
            edgecolor="black", linewidth=1.0 if is_p else 0.5,
            label=f"{row['method']}" + (" (Pareto)" if is_p else ""),
            zorder=4,
        )

    # Give slight breathing room and place labels using the true rendered view box.
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.set_xlim(xlim[0] - 0.05 * (xlim[1] - xlim[0]), xlim[1] + 0.05 * (xlim[1] - xlim[0]))
    ax.set_ylim(ylim[0] - 0.06 * (ylim[1] - ylim[0]), ylim[1] + 0.06 * (ylim[1] - ylim[0]))
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_view = max(xlim[1] - xlim[0], 1e-9)
    y_view = max(ylim[1] - ylim[0], 1e-9)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    candidate_offsets = [
        (22, 18), (-22, -20), (22, -20), (-22, 18),
        (30, 32), (-30, -34), (30, -34), (-30, 32),
        (46, 0), (-46, 0), (0, 42), (0, -42),
    ]
    placed_bboxes = []
    # Annotate points with unambiguous color-matched leader lines.
    for i, (_, row) in enumerate(valid.iterrows()):
        color = palette[i % len(palette)]
        x, y = float(row[x_mean]), float(row[y_mean])
        is_p = bool(front_mask[i])
        chosen = None
        for dx, dy in candidate_offsets:
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
            ann = ax.annotate(
                row["method"],
                (x, y),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                va=va,
                fontsize=8.2,
                color="#111111",
                fontweight="bold" if is_p else "normal",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, lw=0.7, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.95, alpha=0.85, shrinkA=0, shrinkB=4),
                zorder=5,
            )
            bb = ann.get_window_extent(renderer=renderer).expanded(1.06, 1.15)
            if any(bb.overlaps(pb) for pb in placed_bboxes):
                ann.remove()
            else:
                placed_bboxes.append(bb)
                chosen = ann
                break
        if chosen is None:
            dx, dy = candidate_offsets[i % len(candidate_offsets)]
            ha = "left" if dx >= 0 else "right"
            va = "bottom" if dy >= 0 else "top"
            ann = ax.annotate(
                row["method"], (x, y), textcoords="offset points", xytext=(dx, dy),
                ha=ha, va=va, fontsize=8.2, fontweight="bold" if is_p else "normal",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, lw=0.7, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.95, alpha=0.85, shrinkA=0, shrinkB=4),
                zorder=5,
            )
            placed_bboxes.append(ann.get_window_extent(renderer=renderer))
    _ = (x_view, y_view)

    # Connect Pareto-optimal points sorted by x.
    fx = xs[front_mask]
    fy = ys[front_mask]
    order = np.argsort(fx)
    ax.plot(fx[order], fy[order], linestyle="--", color="#222222", linewidth=1.6, alpha=0.8, label="Pareto frontier", zorder=3)

    ax.set_xlabel(x_label, fontsize=10.5)
    ax.set_ylabel(y_label, fontsize=10.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_big_o(binned: pd.DataFrame, fit_summary: dict, out_path: Path):
    """Plot measured per-generation time vs theoretical O(N*S) scaling."""
    if binned.empty or fit_summary.get("status") != "ok":
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Panel 1: Overall binned mean time vs N * S with OLS linear fit.
    ax = axes[0]
    overall = (
        binned.groupby(["training_samples", "best_size"], as_index=False)
        .apply(
            lambda g: pd.Series({
                "mean_time_s": np.average(g["mean_time_s"], weights=g["n_obs"]),
                "n_obs": g["n_obs"].sum(),
            }),
            include_groups=False,
        )
    )
    overall["NS"] = overall["training_samples"] * overall["best_size"]

    unique_N = sorted(overall["training_samples"].unique())
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for i, n_val in enumerate(unique_N):
        sub = overall[overall["training_samples"] == n_val]
        ax.scatter(
            sub["NS"], sub["mean_time_s"],
            s=np.clip(sub["n_obs"] / sub["n_obs"].max() * 140, 22, 140),
            color=colors[i % len(colors)],
            alpha=0.75,
            edgecolor="black", linewidth=0.4,
            label=f"N={int(n_val)}",
        )

    lin = fit_summary["linear_NS_binned_fit"]
    x_grid = np.linspace(overall["NS"].min(), overall["NS"].max(), 200)
    y_grid = lin["intercept"] + lin["coefficients"][0] * x_grid
    ax.plot(
        x_grid, y_grid, "k--", linewidth=1.8,
        label=f"OLS O(N·S): R²={lin['r2']:.3f}",
    )
    ax.set_xlabel("Training samples × Tree size (N · S)", fontsize=10)
    ax.set_ylabel("Mean per-generation time (s)", fontsize=10)
    ax.set_title("Measured Time vs. Theoretical O(N·S)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=8.5, loc="best")

    # Panel 2: Binned mean time vs tree size S, grouped by (method, N).
    ax2 = axes[1]
    styles = ["-", "--", ":"]
    m_colors = {
        "Standard GP": "#1f77b4",
        "Parsimony Pressure GP": "#ff7f0e",
        "Full VRC-GP": "#2ca02c",
    }
    for j, n_val in enumerate(unique_N):
        for method in order_methods(sorted(binned["method"].unique().tolist()), PREFERRED_METHOD_ORDER):
            sub = binned[(binned["training_samples"] == n_val) & (binned["method"] == method)]
            sub = sub[sub["n_obs"] >= 3].sort_values("best_size")
            if len(sub) < 2:
                continue
            ax2.plot(
                sub["best_size"], sub["mean_time_s"],
                linestyle=styles[j % len(styles)],
                color=m_colors.get(method, None),
                linewidth=1.6,
                marker="o", markersize=3,
                label=f"{method} (N={int(n_val)})",
            )
    ax2.set_xlabel("Best tree size S (nodes)", fontsize=10)
    ax2.set_ylabel("Mean per-generation time (s)", fontsize=10)
    ax2.set_title("Per-Generation Time by Method & N", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(fontsize=7.5, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------
# Verification suite (Checks 1, 2, 3)
# ---------------------------------------------------------------------

def run_verification_checks(
    raw_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    pairing_info: dict,
    main_table: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    wtl_long: pd.DataFrame,
    ablation_table: pd.DataFrame | None,
    ablation_raw_path: Path | None,
    ablation_recovery_path: Path | None,
    alpha: float,
) -> dict:
    """Audit pairing, Holm correction family, and table-vs-raw reconciliation."""
    checks = {}

    # Check 1: Pairing integrity.
    methods = pairing_info["methods"]
    expected_pairs_per_metric = len(methods) * (len(methods) - 1) // 2
    pair_counts_ok = bool(
        (pairwise_df["paired_runs"] == pairing_info["complete_paired_blocks"]).all()
    ) if not pairwise_df.empty else False
    # Every method has identical key set inside paired_df.
    key_sets = [
        set(
            paired_df[paired_df["method"] == m][PAIRING_KEYS]
            .itertuples(index=False, name=None)
        )
        for m in methods
    ]
    identical_keys = all(ks == key_sets[0] for ks in key_sets[1:])
    checks["pairing"] = {
        "passed": bool(pairing_info["duplicate_records"] == 0 and pair_counts_ok and identical_keys),
        "duplicate_records": pairing_info["duplicate_records"],
        "identical_key_sets_across_all_methods": identical_keys,
        "all_pairwise_counts_match_complete_blocks": pair_counts_ok,
        **pairing_info,
    }

    # Check 2: Holm correction family verification.
    holm_ok = True
    holm_details = []
    for metric, grp in pairwise_df.groupby("metric"):
        fam_size = len(grp)
        recomputed = holm_correction(grp["p_value"].to_numpy(dtype=float))
        max_diff = float(np.max(np.abs(recomputed - grp["holm_adjusted_p"].to_numpy(dtype=float))))
        order = np.argsort(grp["p_value"].to_numpy(dtype=float))
        adj_sorted = grp["holm_adjusted_p"].to_numpy(dtype=float)[order]
        raw_sorted = grp["p_value"].to_numpy(dtype=float)[order]
        monotone = bool(np.all(np.diff(adj_sorted) >= -1e-15))
        bounded = bool(np.all((adj_sorted >= raw_sorted - 1e-15) & (adj_sorted <= 1.0 + 1e-15)))
        fam_ok = (fam_size == expected_pairs_per_metric) and (max_diff < 1e-12) and monotone and bounded
        holm_ok = holm_ok and fam_ok
        holm_details.append({
            "metric": metric,
            "family_size": fam_size,
            "expected_family_size": expected_pairs_per_metric,
            "max_recompute_diff": max_diff,
            "monotone": monotone,
            "bounded_ge_raw": bounded,
            "significant_count": int((grp["holm_adjusted_p"] < alpha).sum()),
            "passed": fam_ok,
        })
    checks["holm_correction"] = {
        "passed": holm_ok,
        "expected_family_size": expected_pairs_per_metric,
        "per_metric": holm_details,
    }

    # Check 3: Raw-file reconciliation for main table and W/T/L sums.
    max_table_diff = 0.0
    table_ok = True
    for _, row in main_table.iterrows():
        m = row["method"]
        sub = paired_df[paired_df["method"] == m]
        for col, mean_col, std_col in [
            ("test_nmse", "test_nmse_mean", "test_nmse_std"),
            ("test_nrmse", "test_nrmse_mean", "test_nrmse_std"),
            ("node_count", "node_count_mean", "node_count_std"),
            ("tree_depth", "tree_depth_mean", "tree_depth_std"),
            ("runtime_seconds", "runtime_seconds_mean", "runtime_seconds_std"),
        ]:
            if col not in sub.columns or pd.isna(row[mean_col]):
                continue
            vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=float)
            rm = float(np.mean(vals))
            rs = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            dm = abs(rm - float(row[mean_col]))
            ds = abs(rs - float(row[std_col]))
            max_table_diff = max(max_table_diff, dm, ds)
            if max(dm, ds) > 1e-9:
                table_ok = False
        if "exact_symbolic" in sub.columns and pd.notna(row["exact_recovery_pct"]):
            pct = float(sub["exact_symbolic"].astype(float).mean() * 100.0)
            diff = abs(pct - float(row["exact_recovery_pct"]))
            max_table_diff = max(max_table_diff, diff)
            if diff > 1e-9:
                table_ok = False

    wtl_sum_ok = bool(
        ((wtl_long["wins"] + wtl_long["ties"] + wtl_long["losses"]) == wtl_long["paired_runs"]).all()
    ) if not wtl_long.empty else False

    ab_ok = True
    ab_max_diff = 0.0
    if ablation_table is not None and ablation_raw_path is not None and ablation_raw_path.exists():
        ab_raw = pd.read_csv(ablation_raw_path)
        ab_raw = ab_raw[ab_raw["status"] == "success"].copy()
        ab_ok = len(ablation_table) == 4
        for _, row in ablation_table.iterrows():
            sub = ab_raw[ab_raw["method"] == row["method"]]
            dm = abs(float(sub["test_nmse"].mean()) - float(row["test_nmse_mean"]))
            dn = abs(float(sub["tree_size"].mean()) - float(row["node_count_mean"]))
            ab_max_diff = max(ab_max_diff, dm, dn)
            if max(dm, dn) > 1e-9:
                ab_ok = False

    checks["raw_data_reconciliation"] = {
        "passed": bool(table_ok and wtl_sum_ok and ab_ok),
        "main_table_max_abs_diff": max_table_diff,
        "wtl_sums_equal_paired_runs": wtl_sum_ok,
        "ablation_4row_verified": ab_ok,
        "ablation_max_abs_diff": ab_max_diff,
        "raw_total_success_rows": int(len(raw_df)),
    }

    checks["all_passed"] = all(checks[k]["passed"] for k in ("pairing", "holm_correction", "raw_data_reconciliation"))
    return checks


# ---------------------------------------------------------------------
# Markdown report generator
# ---------------------------------------------------------------------

def df_to_md(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without tabulate."""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("N/A" if not np.isfinite(v) else f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(
    out_dir: Path,
    results_path: Path,
    recovery_path: Path | None,
    ablation_path: Path | None,
    main_table: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    wtl_matrices: dict[str, pd.DataFrame],
    ablation_table: pd.DataFrame | None,
    ablation_tests: pd.DataFrame | None,
    ablation_info: dict | None,
    big_o_df: pd.DataFrame,
    big_o_summary: dict,
    verification: dict,
):
    report_path = out_dir / "STEP9_ANALYSIS_REPORT.md"
    lines = [
        "# Step 9 — Statistical Analysis, Tables, Pareto & Big-O Report",
        "",
        f"- **Benchmark results source:** `{results_path}`",
        f"- **Symbolic recovery source:** `{recovery_path if recovery_path else 'not provided'}`",
        f"- **Ablation source:** `{ablation_path if ablation_path else 'not provided'}`",
        f"- **Pairing keys:** `{verification['pairing']['pairing_keys']}`",
        f"- **Complete paired blocks:** **{verification['pairing']['complete_paired_blocks']}** / {verification['pairing']['total_distinct_blocks']} distinct blocks (excluded incomplete: {verification['pairing']['excluded_incomplete_blocks']})",
        f"- **Holm family size per metric:** **{verification['holm_correction']['expected_family_size']}** pairwise comparisons",
        f"- **All automated checks passed:** **{'YES' if verification['all_passed'] else 'NO'}**",
        "",
        "## 1. Main Comparison Table (mean ± std, paired blocks)",
        "",
    ]

    display_main = pd.DataFrame({
        "Method": main_table["method"],
        "Paired Runs": main_table["n_paired_runs"],
        "Exact Rec (%)": main_table["exact_recovery_pct"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%"),
        "Num Rec 1e-6 (%)": main_table["numerical_recovery_1e6_pct"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%"),
        "Test NMSE (mean ± std)": main_table["test_nmse_mean_std"],
        "Test NRMSE (mean ± std)": main_table["test_nrmse_mean_std"],
        "Node Count (mean ± std)": main_table["node_count_mean_std"],
        "Tree Depth (mean ± std)": main_table["tree_depth_mean_std"],
        "Runtime s (mean ± std)": main_table["runtime_seconds_mean_std"],
        "Mean Evals": main_table["mean_evaluations"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}"),
        "Within Budget (%)": main_table["within_budget_pct"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%"),
    })
    lines.append(df_to_md(display_main))
    lines.append("")

    if ablation_table is not None:
        lines.extend([
            "## 2. Four-Row Ablation Table",
            "",
            f"Paired blocks: **{ablation_info['complete_paired_blocks']}** per method across `{ablation_info['pairing_keys']}`.",
            "",
        ])
        display_ab = pd.DataFrame({
            "Method": ablation_table["method"],
            "Runs": ablation_table["n_runs"],
            "Exact Rec (%)": ablation_table["exact_recovery_pct"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%"),
            "Num Rec 1e-6 (%)": ablation_table["numerical_recovery_1e6_pct"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%"),
            "Test NMSE (mean ± std)": ablation_table["test_nmse_mean_std"],
            "Test NRMSE (mean ± std)": ablation_table["test_nrmse_mean_std"],
            "Node Count (mean ± std)": ablation_table["node_count_mean_std"],
            "Tree Depth (mean ± std)": ablation_table["tree_depth_mean_std"],
            "Invalid Before (%)": ablation_table["invalid_rate_before_pct"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.2f}%"),
            "Invalid After (%)": ablation_table["invalid_rate_after_pct"].map(lambda v: "N/A" if pd.isna(v) else f"{v:.2f}%"),
        })
        lines.append(df_to_md(display_ab))
        lines.append("")

    lines.append("## 3. Win / Tie / Loss Tables (Row vs Column; lower is better)")
    lines.append("")
    for metric, mat in wtl_matrices.items():
        lines.append(f"### `{metric}`")
        lines.append("")
        mat_disp = mat.copy()
        mat_disp.insert(0, "Method", mat_disp.index)
        lines.append(df_to_md(mat_disp))
        lines.append("")

    lines.append("## 4. Paired Wilcoxon Signed-Rank + Holm Correction")
    lines.append("")
    lines.append(
        "Lower is better for all metrics. Negative `rank_biserial_effect` indicates "
        "`method_a` tends to be lower (better) than `method_b`. Holm adjustment is applied "
        "separately to all C(K,2) comparisons within each metric family."
    )
    lines.append("")
    pw_cols = [
        "metric", "method_a", "method_b", "paired_runs", "mean_diff_a_minus_b",
        "wins_a", "ties", "losses_a", "rank_biserial_effect", "p_value",
        "holm_adjusted_p", "significant",
    ]
    lines.append(df_to_md(pairwise_df[pw_cols]))
    lines.append("")

    if big_o_summary.get("status") == "ok":
        lin = big_o_summary["linear_NS_binned_fit"]
        ll = big_o_summary["loglog_exponents"]
        lines.extend([
            "## 5. Per-Generation Runtime vs. Theoretical Big-O",
            "",
            f"- Generation rows analyzed: **{big_o_summary['total_generation_rows']:,}**",
            f"- Unique training sample sizes (`N`): `{big_o_summary['unique_N_values']}`",
            f"- Tree size range (`S`): `{big_o_summary['tree_size_range'][0]} .. {big_o_summary['tree_size_range'][1]}`",
            f"- Binned `O(N·S)` OLS fit: `mean_T = {lin['intercept']:.5f} + {lin['coefficients'][0]:.3e} * (N * S)` (**R² = {lin['r2']:.4f}**)",
            f"- Empirical log-log fit (`{ll['model']}`): `alpha_N = {ll['alpha_N']}`, `beta_S = {ll['beta_S']}`, `R² = {ll['r2']}`",
            "",
            df_to_md(big_o_df),
            "",
        ])

    lines.extend([
        "## 6. Automated Verification Summary",
        "",
        f"- **Pairing check:** `{'PASS' if verification['pairing']['passed'] else 'FAIL'}` "
        f"(duplicates={verification['pairing']['duplicate_records']}, "
        f"identical_keys={verification['pairing']['identical_key_sets_across_all_methods']}, "
        f"pairwise_counts_ok={verification['pairing']['all_pairwise_counts_match_complete_blocks']})",
        f"- **Holm correction check:** `{'PASS' if verification['holm_correction']['passed'] else 'FAIL'}` "
        f"(family_size={verification['holm_correction']['expected_family_size']})",
        f"- **Raw-file reconciliation:** `{'PASS' if verification['raw_data_reconciliation']['passed'] else 'FAIL'}` "
        f"(main_max_diff={verification['raw_data_reconciliation']['main_table_max_abs_diff']:.2e}, "
        f"wtl_sums_ok={verification['raw_data_reconciliation']['wtl_sums_equal_paired_runs']}, "
        f"ablation_4row_ok={verification['raw_data_reconciliation']['ablation_4row_verified']})",
        "",
        "## 7. Generated Figures",
        "",
        "- `pareto_nmse_vs_nodes.png`",
        "- `pareto_nrmse_vs_runtime.png`",
        "- `pareto_ablation_nmse_vs_nodes.png`",
        "- `big_o_scaling.png`",
        "",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Step 9 unified analysis: Wilcoxon+Holm, W/T/L, ablation, main table, Pareto & Big-O."
    )
    parser.add_argument("--results", default="results/step8_parallel_test/baseline_results.csv")
    parser.add_argument("--recovery", default=None, help="Optional symbolic_recovery.csv matching --results.")
    parser.add_argument("--ablation", default="results/four_way_ablation_stage4.csv")
    parser.add_argument("--ablation-recovery", default="results/symbolic_recovery_stage4.csv")
    parser.add_argument(
        "--generation-csv",
        nargs="+",
        default=["results/step8_parallel_test/generation_metrics.csv"],
        help="One or more generation_metrics.csv files for Big-O regression.",
    )
    parser.add_argument("--output-dir", default="results/step9_analysis")
    parser.add_argument("--tie-tol", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    args = parser.parse_args()

    results_path = resolve_path(args.results)
    recovery_path = resolve_path(args.recovery)
    ablation_path = resolve_path(args.ablation) if args.ablation else None
    ablation_recovery_path = resolve_path(args.ablation_recovery) if args.ablation_recovery else None
    gen_paths = [resolve_path(p) for p in args.generation_csv]
    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = pd.read_csv(results_path)
    rec_csv = pd.read_csv(recovery_path) if (recovery_path and recovery_path.exists()) else None
    df = normalize_benchmark_df(raw_csv, rec_csv)

    methods = order_methods(sorted(df["method"].unique().tolist()), PREFERRED_METHOD_ORDER)
    paired_df, pairing_info = filter_complete_blocks(df, PAIRING_KEYS, methods)

    # 1. Main table
    main_table = build_main_table(paired_df, methods, all_success_df=df)
    main_table.to_csv(out_dir / "main_table.csv", index=False)

    # 2. Paired Wilcoxon + Holm + Win/Tie/Loss across all methods
    pairwise_df, wtl_long, wtl_matrices = build_pairwise_and_wtl(
        paired_df=paired_df,
        methods=methods,
        metrics=DEFAULT_METRICS,
        pairing_keys=PAIRING_KEYS,
        tie_tol=args.tie_tol,
        alpha=args.alpha,
        n_resamples=args.n_resamples,
    )
    pairwise_df.to_csv(out_dir / "pairwise_wilcoxon_holm.csv", index=False)
    wtl_long.to_csv(out_dir / "win_tie_loss_long.csv", index=False)
    for metric, mat in wtl_matrices.items():
        mat.to_csv(out_dir / f"win_tie_loss_matrix_{metric}.csv")

    # 3. 4-row ablation table + ablation paired tests
    ablation_table = ablation_tests = ablation_info = None
    if ablation_path is not None and ablation_path.exists():
        ablation_table, ablation_tests, ablation_info = build_ablation_4row_table(
            ablation_path=ablation_path,
            ablation_recovery_path=ablation_recovery_path,
            tie_tol=args.tie_tol,
            alpha=args.alpha,
            n_resamples=args.n_resamples,
        )
        ablation_table.to_csv(out_dir / "ablation_table_4row.csv", index=False)
        ablation_tests.to_csv(out_dir / "ablation_pairwise_wilcoxon_holm.csv", index=False)

    # 4. Big-O fit
    big_o_df, binned_gen, big_o_summary = fit_big_o(gen_paths)
    if not big_o_df.empty:
        big_o_df.to_csv(out_dir / "big_o_fit.csv", index=False)
        (out_dir / "big_o_fit.json").write_text(
            json.dumps(big_o_summary, indent=2), encoding="utf-8"
        )

    # 5. Pareto and Big-O plots
    plot_pareto(
        main_table,
        x_mean="node_count_mean", y_mean="test_nmse_mean",
        x_std="node_count_std", y_std="test_nmse_std",
        x_label="Mean Node Count (lower is simpler)",
        y_label="Mean Test NMSE (lower is better)",
        title=f"Pareto Frontier: Accuracy vs. Complexity ({len(methods)} methods, n={pairing_info['complete_paired_blocks']} paired runs)",
        out_path=out_dir / "pareto_nmse_vs_nodes.png",
    )
    plot_pareto(
        main_table,
        x_mean="runtime_seconds_mean", y_mean="test_nrmse_mean",
        x_std="runtime_seconds_std", y_std="test_nrmse_std",
        x_label="Mean Runtime (s, lower is faster)",
        y_label="Mean Test NRMSE (lower is better)",
        title=f"Pareto Frontier: Accuracy vs. Runtime ({len(methods)} methods, n={pairing_info['complete_paired_blocks']} paired runs)",
        out_path=out_dir / "pareto_nrmse_vs_runtime.png",
    )
    if ablation_table is not None:
        plot_pareto(
            ablation_table,
            x_mean="node_count_mean", y_mean="test_nmse_mean",
            x_std="node_count_std", y_std="test_nmse_std",
            x_label="Mean Node Count (lower is simpler)",
            y_label="Mean Test NMSE (lower is better)",
            title=f"Ablation Pareto Frontier (4 variants, n={ablation_info['complete_paired_blocks']} paired runs)",
            out_path=out_dir / "pareto_ablation_nmse_vs_nodes.png",
        )
    if not binned_gen.empty:
        plot_big_o(binned_gen, big_o_summary, out_dir / "big_o_scaling.png")

    # 6. Automated verification checks
    verification = run_verification_checks(
        raw_df=df,
        paired_df=paired_df,
        pairing_info=pairing_info,
        main_table=main_table,
        pairwise_df=pairwise_df,
        wtl_long=wtl_long,
        ablation_table=ablation_table,
        ablation_raw_path=ablation_path,
        ablation_recovery_path=ablation_recovery_path,
        alpha=args.alpha,
    )
    (out_dir / "STEP9_VERIFICATION.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )

    # 7. Markdown report
    write_report(
        out_dir=out_dir,
        results_path=results_path,
        recovery_path=recovery_path,
        ablation_path=ablation_path,
        main_table=main_table,
        pairwise_df=pairwise_df,
        wtl_matrices=wtl_matrices,
        ablation_table=ablation_table,
        ablation_tests=ablation_tests,
        ablation_info=ablation_info,
        big_o_df=big_o_df,
        big_o_summary=big_o_summary,
        verification=verification,
    )

    print(f"Step 9 analysis complete -> {out_dir}")
    print(f"Methods ({len(methods)}): {methods}")
    print(f"Paired blocks: {pairing_info['complete_paired_blocks']} / {pairing_info['total_distinct_blocks']} (excluded: {pairing_info['excluded_incomplete_blocks']})")
    print(f"Verification ALL PASSED: {verification['all_passed']}")
    print(f"  Pairing:        {verification['pairing']['passed']}")
    print(f"  Holm family:    {verification['holm_correction']['passed']} (size={verification['holm_correction']['expected_family_size']})")
    print(f"  Reconciliation: {verification['raw_data_reconciliation']['passed']} (max_diff={verification['raw_data_reconciliation']['main_table_max_abs_diff']:.2e})")


if __name__ == "__main__":
    main()
