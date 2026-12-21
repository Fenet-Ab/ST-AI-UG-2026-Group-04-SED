# Experimental Configuration

## 1. Benchmark

The evaluation uses six selected equations from the Feynman physics symbolic regression benchmark.

The datasets were generated locally using `symbolic-regression-toolkit` version 1.6.0 with:

- Number of samples per equation: 10,000
- Generation seed: 42
- Dataset generation: Forced regeneration

These are locally generated samples for selected Feynman equations, not a claim that the original benchmark data files were used unchanged.

## 2. Selected Equations

| Dataset | Target Equation |
|---|---|
| I.12.1 | X_0 * X_1 |
| I.14.3 | X_0 * X_1 * X_2 |
| I.14.4 | 0.5 * X_0 * X_1^2 |
| I.39.1 | 1.5 * X_0 * X_1 |
| II.3.24 | X_0 / (4 * pi * X_1^2) |
| II.38.14 | X_0 / (2 * (1 + X_1)) |

## 3. Dataset Splitting

Each generated dataset was divided into:

| Split | Samples |
|---|---:|
| Training | 7,000 |
| Validation | 1,500 |
| Testing | 1,500 |
| Total | 10,000 |

A random permutation with seed 42 was used for splitting.

For the integrated discovery experiments, 2,000 samples were selected from the training split for the search process.

Validation and test sets were kept separate from the search process.

## 4. Expression Grammar

The expression grammar used in the implementation includes:

### Binary Operators

- Addition (+)
- Subtraction (-)
- Multiplication (*)
- Division (/)

### Unary Operators

- Square

### Terminals

- Input variables (X_i)
- Numerical constants
- Fixed mathematical constant Pi (in the updated grammar)

The Pi terminal was added after the historical ablation and noise experiments. Consequently, those earlier experiments used a different expression grammar from the newer Pi-enabled experiment.

The Pi terminal represents a fixed mathematical constant and is not optimized as an ordinary numerical constant.

## 5. Compared Methods

The experiments use the following methods:

- **Standard GP:** Baseline genetic programming implementation.
- **Full VRC-GP:** The proposed framework with its implemented components.
- **Ablation - No Repair:** Evaluates the framework without validity repair.
- **Ablation - No Complexity:** Evaluates the framework without the complexity penalty.
- **Ablation - No Constant Optimization:** Evaluates the framework without numerical constant optimization.

The ablation variants are intended to investigate the contribution of individual VRC-GP components.

## 6. Historical Ablation Experiment

The historical repeated ablation experiment contains:

- Six Feynman equations.
- Five methods.
- Three random seeds.
- 90 total experiment records.
- All 90 records completed successfully.

The experiment results are stored in:

`ablation_feynman_repeated.csv`

The backup file is:

`ablation_feynman_repeated_backup.csv`

These experiments were conducted before the Pi terminal was introduced.

## 7. Historical Noise Experiment

The historical noise experiment contains:

- Six Feynman equations.
- Two methods: Standard GP and Full VRC-GP.
- Three random seeds: 7, 21, and 42.
- Three training noise levels: 1%, 5%, and 10%.
- 108 total experiment records.
- All 108 records completed successfully.

Gaussian noise was added to training targets. Its standard deviation was calculated as the selected noise percentage multiplied by the standard deviation of the clean search targets.

Evaluation metrics were calculated using clean target values.

The results are stored in:

`noise_feynman_repeated_v2.csv`

These experiments used the earlier expression grammar without the fixed Pi terminal.

## 8. Pi-Enabled Experiment

The focused Pi-enabled experiment uses:

- Feynman equation II.3.24.
- Standard GP and Full VRC-GP.
- Three random seeds: 7, 21, and 42.
- Three training noise levels: 1%, 5%, and 10%.
- 18 total experiment records.
- All 18 records completed successfully.

The experiment used:

- Population size: 40
- Number of generations: 20

The results are stored in:

`pi_feynman_II_3_24.csv`

This is a focused noisy-training experiment, not a clean-data six-equation comparison.

The experiment evaluates the updated expression grammar containing the fixed Pi terminal.

## 9. Evaluation Metrics

The experimental analysis uses the following metrics where available:

- **RMSE:** Root Mean Squared Error.
- **NRMSE:** Normalized Root Mean Squared Error.
- **MAE:** Mean Absolute Error.
- **R-squared (R²):** Coefficient of determination.
- **Tree size:** Number of expression-tree nodes.
- **Tree depth:** Maximum expression-tree depth.
- **Runtime:** Experiment execution time.
- **Symbolic equivalence:** Whether a discovered expression matches or is mathematically equivalent to its target equation.

Symbolic equivalence results are available in the earlier symbolic recovery analysis. They are not calculated uniformly across all experiment groups.

Lower RMSE, NRMSE, and MAE indicate lower prediction error. Smaller expression trees indicate lower structural complexity.

## 10. Statistical Analysis

Paired two-sided permutation-based Wilcoxon signed-rank tests were used to compare Full VRC-GP and Standard GP.

The statistical analysis used:

- Statistical test: Wilcoxon signed-rank test with permutation-based p-value estimation.
- Alternative hypothesis: Two-sided.
- Number of resamples: 100,000.
- Random seed: 42.
- Significance threshold: 0.05.

The historical ablation comparison used 18 paired runs. Each historical noise-level comparison also used 18 paired runs.

Each Pi-enabled noise-level comparison used only three paired runs.

The analysis was conducted separately for each experiment and noise level. No multiple-comparison correction was applied.

The statistical results are reported in:

`phase6_analysis/tables/statistical_comparison.csv`

The complete analysis is documented in:

`phase6_analysis/PHASE6_ANALYSIS_REPORT.md`

## 11. Reproducibility Notes

The project includes Python source code, experiment scripts, requirements, test files, CSV outputs, and generated plots.

The exact configuration for each experiment should be checked against its corresponding execution script.

Parameters from the Pi-enabled experiment should not be assumed to apply to the historical ablation or noise experiments.

The experiments use fixed random seeds for reproducibility, although results may also depend on the software environment and numerical libraries.
