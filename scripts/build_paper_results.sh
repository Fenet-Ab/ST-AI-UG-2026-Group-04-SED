#!/usr/bin/env bash
# Rebuilds every table, figure and number of the paper from the run records.
# Later files replace earlier runs of the same method, equation, noise and seed.
set -euo pipefail
cd "$(dirname "$0")/.."
R=results/revision

.venv/bin/python scripts/analyze_revision.py \
    $R/budget_10000/*/seed_*/baseline_results.csv \
    $R/tuned_pysr/budget_10000/*/seed_*/baseline_results.csv \
    $R/upgraded_search/budget_10000/*/seed_*/baseline_results.csv \
    $R/udsr/budget_10000/*/seed_*/baseline_results.csv \
    $R/ai_feynman/budget_10000/*/seed_*/baseline_results.csv \
    --output-dir $R/analysis > $R/analysis/report.txt &
small=$!
.venv/bin/python scripts/analyze_revision.py \
    $R/budget_100000/feynman/seed_*/baseline_results.csv \
    $R/tuned_pysr/budget_100000/feynman/seed_*/baseline_results.csv \
    $R/upgraded_search/budget_100000/feynman/seed_*/baseline_results.csv \
    $R/upgraded_search/budget_100000/feynman_longer_time_limit/seed_*/baseline_results.csv \
    --output-dir $R/analysis --label large_budget_ > $R/analysis/report_large_budget.txt &
large=$!
wait $small
wait $large
.venv/bin/python scripts/make_paper_tables.py $R/analysis
