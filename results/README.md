# Experimental Results

This directory contains the experimental results produced during the
development and evaluation of the Validity-Repair and Complexity-Aware
Genetic Programming (VRC-GP) framework for symbolic equation discovery.

The experiments use six selected equations from the Feynman physics
symbolic regression benchmark. The datasets were generated locally.
The results are stored in CSV files, while visualizations and analysis
outputs are organized in dedicated directories.

## 1. Directory Contents

### Experimental CSV Files

| File | Description |
|---|---|
| `ablation_feynman_repeated.csv` | Repeated ablation experiments comparing Standard GP, Full VRC-GP, and three ablation variants. |
| `ablation_feynman_repeated_backup.csv` | Backup of earlier ablation experiment results. |
| `noise_feynman_repeated_v2.csv` | Noise experiments comparing Standard GP and Full VRC-GP under different training noise levels. |
| `pi_feynman_II_3_24.csv` | Focused Pi-enabled experiment on Feynman equation II.3.24. |
| `symbolic_recovery_analysis.csv` | Symbolic recovery and mathematical equivalence analysis of earlier experiment results. |
| `vrc_gp_integrated_feynman.csv` | Results from an earlier integrated VRC-GP Feynman experiment. |

### Summary and Analysis Files

| File or Directory | Description |
|---|---|
| `README.md` | Overview of the experimental results and directory contents. |
| `EXPERIMENT_CONFIG.md` | Experimental datasets, configurations, methods, and evaluation metrics. |
| `RESULTS_SUMMARY.md` | Summary and interpretation of the experimental findings. |
| `metrics/` | Aggregated metric summary CSV files. |
| `phase6_analysis/` | Final analysis report, comparison tables, statistical results, and Phase 6 plots. |
| `discovered_equations/` | Exported discovered equations in CSV and Markdown formats. |
| `plots/` | Figures generated from the experimental results. |

## 2. Experimental Comparisons

### 2.1 Ablation Study

The historical ablation experiment evaluates the contribution of individual
VRC-GP components.

The methods include:

- Standard GP
- Full VRC-GP
- Ablation - No Repair
- Ablation - No Complexity
- Ablation - No Constant Optimization

The experiment evaluates prediction performance and records expression
complexity, runtime, and other evaluation metrics.

It contains 90 experiment records across six equations, five methods,
and three random seeds.

### 2.2 Noise Experiment

The historical noise experiment investigates how training-target noise
affects symbolic equation discovery.

It compares Standard GP and Full VRC-GP at noise levels of:

- 1%
- 5%
- 10%

The experiment contains 108 records across six equations, two methods,
three noise levels, and three random seeds.

Gaussian noise was added to training targets. Evaluation metrics were
calculated using clean target values.

### 2.3 Pi-Enabled Experiment

The Pi-enabled experiment evaluates the updated expression grammar
containing a fixed mathematical Pi terminal.

The focused experiment uses Feynman equation II.3.24 and compares
Standard GP with Full VRC-GP at the tested noise levels.

It contains 18 experiment records.

This experiment is separate from the historical six-equation ablation
and noise experiments.

### 2.4 Symbolic Recovery Analysis

The symbolic recovery analysis examines whether discovered expressions
match or are mathematically equivalent to their known target equations.

This analysis was generated from earlier experiment results. Those
results predate the addition of the Pi terminal and should not be
confused with the newer Pi-enabled experiment.

## 3. Phase 6 Analysis

The `phase6_analysis/` directory contains the final experimental
analysis outputs.

### Analysis Report

`phase6_analysis/PHASE6_ANALYSIS_REPORT.md`

This report describes the comparisons, experimental findings,
statistical tests, and P1-P5 implementation evidence.

### Analysis Tables

| File | Description |
|---|---|
| `phase6_analysis/tables/comparison_summary.csv` | Summary of the experimental comparisons. |
| `phase6_analysis/tables/all_experiment_records_for_analysis.csv` | Combined experiment records used in the analysis. |
| `phase6_analysis/tables/prisma_p1_p5_evidence.csv` | Evidence mapping the implemented framework components to the P1-P5 research objectives. |
| `phase6_analysis/tables/statistical_comparison.csv` | Paired statistical comparison results. |

### Statistical Analysis

The analysis uses paired two-sided Wilcoxon signed-rank tests with
permutation-based p-value estimation.

The tests use 100,000 resamples and random seed 42. Comparisons are
conducted separately for each experiment and noise level.

The historical comparisons use 18 paired runs per comparison.
The Pi-enabled comparisons use only three paired runs per noise level.

The reported comparisons did not establish statistically significant
differences at the 0.05 significance threshold. This does not establish
that the methods are equivalent.

No multiple-comparison correction was applied.

### Phase 6 Plots

The `phase6_analysis/plots/` directory contains:

| Figure | Description |
|---|---|
| `historical_ablation_pre_pi_r2_vs_tree_complexity.png` | Test R² versus expression-tree complexity for the historical ablation experiment. |
| `historical_noise_pre_pi_r2_vs_tree_complexity.png` | Test R² versus expression-tree complexity for the historical noise experiment. |
| `pi_enabled_focused_experiment_r2_vs_tree_complexity.png` | Test R² versus expression-tree complexity for the Pi-enabled experiment. |

## 4. Exported Discovered Equations

The `discovered_equations/` directory contains:

| File | Description |
|---|---|
| `best_discovered_equations.csv` | Exported selected expressions and their associated experiment information. |
| `best_discovered_equations.md` | Markdown version of the exported expressions. |

A total of 72 expressions were exported from the available ablation,
noise, and Pi-enabled experiment groups.

Expression selection used validation NRMSE rather than test performance.

## 5. Original Experimental Plots

The `plots/` directory contains the original experimental visualizations.

| Figure | Description |
|---|---|
| `01_overall_ablation.png` | Overall comparison of the five ablation methods. |
| `02_dataset_comparison.png` | Test NRMSE comparison across individual Feynman equations. |
| `03_noise_robustness.png` | Comparison under different training noise levels. |
| `04_runtime_comparison.png` | Average runtime comparison across ablation methods. |
| `05_pi_experiment.png` | Pi-enabled experiment on Feynman equation II.3.24. |

## 6. Important Experimental Notes

1. The historical ablation and noise experiments were conducted before
   the Pi terminal was added to the expression grammar.
2. The Pi-enabled experiment is a separate focused experiment on II.3.24.
3. The symbolic recovery analysis corresponds to earlier results and
   should not be treated as a Pi-enabled recovery analysis.
4. The experiments cover six selected Feynman equations, not the entire
   100-equation Feynman benchmark.
5. A lower NRMSE indicates better prediction performance.
6. Experimental results should be interpreted together with expression
   complexity, runtime, and symbolic recovery rather than prediction
   error alone.
7. The statistical comparisons did not demonstrate significant
   differences at the 0.05 threshold. The small Pi-enabled sample size
   limits the strength of conclusions from that experiment.
8. Test metrics are used for final evaluation and descriptive reporting,
   not for selecting discovered expressions.

## 7. Reusing the Results

The CSV files can be opened using spreadsheet software or Python with
Pandas. The PNG figures can be viewed directly without executing the
experiments again.

For experimental settings, see `EXPERIMENT_CONFIG.md`.

For interpretation of the measured findings, see `RESULTS_SUMMARY.md`.

For detailed Phase 6 analysis, see
`phase6_analysis/PHASE6_ANALYSIS_REPORT.md`.
