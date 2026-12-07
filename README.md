# VRC-GP: Validity-Repair and Complexity-Aware Genetic Programming

A from-scratch implementation of **Validity-Repair and Complexity-Aware Genetic Programming (VRC-GP)** for symbolic equation discovery. The framework represents candidate equations as expression trees and combines genetic programming, validity repair, complexity-aware fitness, and numerical constant optimization.

The implementation is evaluated on six locally generated equations from the Feynman physics symbolic regression benchmark using `symbolic-regression-toolkit` 1.6.0. The local datasets are not claimed to be unchanged copies of the original benchmark files.

## Table of Contents

- [Project Overview](#project-overview)
- [How VRC-GP Works](#how-vrc-gp-works)
- [Expression Grammar](#expression-grammar)
- [Research Objectives](#research-objectives)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Running the Tests](#running-the-tests)
- [Running Experiments](#running-experiments)
- [Datasets and Splits](#datasets-and-splits)
- [Evaluation Metrics](#evaluation-metrics)
- [Experimental Results](#experimental-results)
- [Important Limitations](#important-limitations)
- [Public API](#public-api)
- [Reproducibility](#reproducibility)

## Project Overview

Symbolic regression searches for an explicit mathematical expression that relates input variables to observed targets. Unlike a conventional opaque predictive model, a discovered expression can be displayed, inspected, simplified, or used in further scientific analysis.

This project implements the core symbolic regression pipeline itself rather than relying on a third-party symbolic regression solver. It includes:

- Random expression-tree population initialization
- Tournament selection
- Subtree crossover and mutation
- Complexity-aware fitness evaluation
- Validity repair for selected invalid expressions
- Derivative-free numerical constant optimization
- RMSE, NRMSE, MAE, and R² evaluation
- Ablation, noise-robustness, and Pi-terminal benchmarks
- Statistical and symbolic-recovery analysis

## How VRC-GP Works

1. **Initialize a population**
   - Full and grow-style random trees are generated.
   - The population also contains variable-product and squared-variable seed structures.

2. **Repair expressions**
   - Invalid constants, variable indices, division denominators, unsupported nodes, and excessive tree depth are repaired where configured.

3. **Calculate fitness**
   - Prediction error is normalized by the standard deviation of the targets.
   - A complexity penalty is added from the expression-tree size:

   $$\text{fitness}=\frac{RMSE}{\max(\sigma_y,10^{-12})}+w_{complexity}\times \text{tree size}$$

4. **Select and generate offspring**
   - Tournament selection chooses parents.
   - Subtree crossover and mutation generate offspring.
   - Offspring exceeding the configured depth are replaced or rejected as implemented.

5. **Optimize constants**
   - Numerical `ConstantNode` values may be optimized using SciPy `Nelder-Mead`.
   - The tree structure is preserved.
   - Fixed `PiNode` terminals are not optimized as ordinary constants.

6. **Evaluate and retain the best expression**
   - The best combined-fitness expression is retained as an elitist copy.
   - Final RMSE and generation history are returned.

## Expression Grammar

| Category | Supported Elements |
|---|---|
| Binary operators | `+`, `-`, `*`, `/` |
| Unary operators | `square` |
| Variables | `X_0`, `X_1`, ... |
| Numerical constants | Optimizable floating-point values |
| Fixed constant | `pi` |

Examples:

- `X_0 + X_1`
- `(X_0 * X_1)`
- `(X_0 / (4 * pi * (X_1)^2))`
- `((X_0)^2 * X_1)`

The fixed Pi terminal was introduced after the historical ablation and noise experiments. Historical results using the pre-Pi grammar are not directly equivalent to Pi-enabled experiments.

## Research Objectives

| Objective | Implementation |
|---|---|
| P1 | Derivative-free search through initialization, mutation, crossover, tournament selection, and generational evolution |
| P2 | Normalized prediction error combined with an expression-size complexity penalty |
| P3 | Repairs for non-finite constants, invalid variables, unsafe division, excessive depth, and unsupported nodes |
| P4 | Nelder-Mead optimization of numerical constants while retaining expression structure |
| P5 | Core expression, evaluation, repair, and genetic programming components implemented in the project source |

Validity repair addresses the implemented rules and checked search samples. It does not guarantee validity for every possible unseen input.

## Repository Structure

```text
symbolic-equation-discovery/
├── data/
│   ├── raw/feynman/                 # Raw dataset files and metadata
│   ├── splits/feynman/              # Train, validation, and test splits
│   ├── evaluation/feynman/          # Evaluation metadata and ground truth
│   └── metadata/                    # Dataset metadata
├── src/vrc_gp/
│   ├── expression/
│   │   ├── nodes.py                 # Expression node types
│   │   ├── tree.py                  # Tree copy, traversal, depth, and formatting
│   │   ├── evaluator.py             # NumPy expression evaluation
│   │   └── repair.py                # Validity repair rules
│   └── gp/
│       ├── algorithm.py             # Main genetic programming loop
│       ├── initialization.py        # Population and terminal generation
│       ├── operators.py             # Mutation and subtree crossover
│       ├── selection.py             # Tournament selection
│       ├── fitness.py               # RMSE and complexity-aware fitness
│       └── constant_optimization.py # SciPy Nelder-Mead constant optimization
├── scripts/
│   ├── run_ablation_benchmark.py    # Ablation benchmark
│   ├── run_noise_benchmark.py        # Noise-robustness benchmark
│   ├── run_pi_benchmark.py           # Pi-enabled benchmark
│   ├── summarize_metrics.py          # Aggregate metric summaries
│   ├── plot_results.py               # Experimental plots
│   ├── export_discovered_equations.py# Validation-selected equation export
│   └── run_phase6_analysis.py        # Statistical and evidence analysis
├── tests/test_core.py                 # Unit and integration tests
├── results/
│   ├── *.csv                         # Raw and summarized experiment outputs
│   ├── discovered_equations/         # Exported expressions
│   ├── metrics/                      # Aggregated metrics
│   ├── plots/                        # Benchmark figures
│   └── phase6_analysis/              # Statistical report and tables
├── requirements.txt
└── README.md
```

## Installation

A virtual environment is recommended.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas matplotlib sympy symbolic-regression-toolkit tqdm
```

The repository also provides `requirements.txt`. It is an environment snapshot containing the core scientific packages and additional packages from the user's system environment. Install only the core packages above if an unrelated package prevents installation.

## Quick Start

Run the core framework on a simple dataset:

```python
import numpy as np

from src.vrc_gp.gp.algorithm import genetic_programming
from src.vrc_gp.expression import evaluate

rng = np.random.default_rng(42)
X = rng.uniform(-5.0, 5.0, size=(500, 2))
y = X[:, 0] + X[:, 1]

best_tree, best_rmse, history = genetic_programming(
    X,
    y,
    population_size=40,
    generations=20,
    max_depth=3,
    use_repair=True,
    crossover_rate=0.8,
    mutation_rate=0.2,
    tournament_size=3,
    random_seed=42,
    complexity_weight=0.01,
    constant_optimization_rate=0.1,
    constant_optimization_iterations=25,
)

print(best_tree)
print("RMSE:", best_rmse)
print("Size:", best_tree.size())
print("Depth:", best_tree.depth())
print("Predictions:", evaluate(best_tree, X)[:5])
```

Basic expression construction:

```python
from src.vrc_gp.expression import (
    ConstantNode,
    OperatorNode,
    VariableNode,
    ExpressionTree,
)

expression = ExpressionTree(
    OperatorNode("*", [
        ConstantNode(1.5),
        VariableNode(0),
    ])
)

print(expression)  # (1.5 * X_0)
```

## Running the Tests

```bash
python -m unittest tests/test_core.py -v
```

The tests cover:

- Addition and division evaluation
- Repair of division by zero
- Repair of invalid variable indices
- Pi-terminal evaluation and repair
- Complexity-aware fitness ordering
- Constant optimization
- Valid finite predictions from an integrated GP run
- Maximum depth of returned expressions

## Running Experiments

Run the benchmark scripts from the repository root:

```bash
python scripts/run_ablation_benchmark.py
python scripts/run_noise_benchmark.py
python scripts/run_pi_benchmark.py
python scripts/summarize_metrics.py
python scripts/plot_results.py
python scripts/run_phase6_analysis.py
python scripts/export_discovered_equations.py
python scripts/analyze_symbolic_recovery.py
```

The scripts use paths relative to the repository root and preserve an existing output file rather than overwriting it. Rename or remove a result CSV before rerunning the corresponding experiment.

## Datasets and Splits

The benchmark configuration uses six selected Feynman equations:

| Dataset | Target Equation |
|---|---|
| I.12.1 | `X_0 * X_1` |
| I.14.3 | `X_0 * X_1 * X_2` |
| I.14.4 | `0.5 * X_0 * X_1^2` |
| I.39.1 | `1.5 * X_0 * X_1` |
| II.3.24 | `X_0 / (4 * pi * X_1^2)` |
| II.38.14 | `X_0 / (2 * (1 + X_1))` |

Each dataset has 10,000 locally generated samples divided as:

| Split | Samples |
|---|---:|
| Training | 7,000 |
| Validation | 1,500 |
| Test | 1,500 |

The benchmark scripts select 2,000 training samples for symbolic search. Validation and test data remain separate and are used only for evaluation. Dataset splitting uses seed 42.

## Evaluation Metrics

- **RMSE**: Root mean squared prediction error
- **NRMSE**: RMSE normalized by target standard deviation
- **MAE**: Mean absolute prediction error
- **R²**: Coefficient of determination
- **Tree size**: Number of expression-tree nodes
- **Tree depth**: Maximum root-to-terminal edge count
- **Runtime**: Wall-clock experiment duration
- **Symbolic equivalence**: Exact or mathematically equivalent recovery, where available

Lower RMSE, NRMSE, and MAE indicate better prediction accuracy. A smaller tree normally indicates lower structural complexity.

## Experimental Results

The `results/` directory contains raw experimental records, aggregate summaries, plots, exported equations, statistical tables, and a Phase 6 report.

### Historical Ablation Study

The historical repeated ablation experiment compared five methods over six equations and three seeds: 90 successful records in total.

| Method | Mean Test NRMSE | Mean Tree Size | Mean Runtime (s) |
|---|---:|---:|---:|
| Full VRC-GP | 0.149185 | 7.00 | 0.2630 |
| Standard GP | 0.339039 | 7.28 | 0.0884 |
| Ablation - No Repair | 0.163136 | 6.39 | 0.2112 |
| Ablation - No Complexity | 0.154889 | 8.33 | 0.2698 |
| Ablation - No Constant Optimization | 0.316781 | 6.56 | 0.1174 |

These experiments occurred before the Pi terminal was added. In the aggregate historical results:

- Full VRC-GP had the lowest mean test NRMSE.
- Removing constant optimization greatly reduced accuracy.
- Removing the complexity penalty produced larger average trees.
- Repair's independent aggregate effect was not large under this configuration.

### Historical Noise Study

Gaussian noise was added to 2,000 clean search targets at 1%, 5%, and 10% of target standard deviation. Metrics were calculated against clean targets.

| Noise | Full VRC-GP Mean NRMSE | Standard GP Mean NRMSE |
|---:|---:|---:|
| 1% | 0.149210 | 0.312719 |
| 5% | 0.128852 | 0.338471 |
| 10% | 0.149105 | 0.339039 |

Full VRC-GP had lower aggregate mean NRMSE at every tested historical noise level. This does not demonstrate universal noise robustness.

### Pi-Enabled Focused Experiment

A separate Pi-enabled experiment used equation II.3.24, seeds 7, 21, and 42, and 1%, 5%, and 10% noise.

| Method | Aggregate Mean Test NRMSE |
|---|---:|
| Full VRC-GP | 0.369865 |
| Standard GP | 0.278307 |

Standard GP had lower aggregate mean test NRMSE in this small focused experiment. Adding a useful terminal did not guarantee exact recovery or superior predictive performance.

### Statistical Analysis

Phase 6 analysis used paired two-sided permutation-based Wilcoxon signed-rank tests with 100,000 resamples and seed 42. No multiple-comparison correction was applied.

- Historical ablation: 18 paired runs; `p = 0.203538`
- Historical noise at 1%, 5%, and 10%: `p = 0.229298`, `0.092779`, and `0.203538`
- Pi-enabled 1%, 5%, and 10% noise: `p = 1.000000`, `1.000000`, and `0.500000`

No comparison reached the 0.05 significance threshold. The experiments therefore do not establish statistical superiority or equivalence, and the Pi-enabled sample size is especially small.

### Exported Equations

The project exports 72 expressions from available ablation, noise, and Pi-enabled experiment groups. Expression selection uses validation NRMSE, not test NRMSE.

See:

- [`results/RESULTS_SUMMARY.md`](results/RESULTS_SUMMARY.md)
- [`results/EXPERIMENT_CONFIG.md`](results/EXPERIMENT_CONFIG.md)
- [`results/phase6_analysis/PHASE6_ANALYSIS_REPORT.md`](results/phase6_analysis/PHASE6_ANALYSIS_REPORT.md)
- [`results/discovered_equations/best_discovered_equations.md`](results/discovered_equations/best_discovered_equations.md)

## Important Limitations

- Only six selected Feynman equations were evaluated, not the complete benchmark.
- Historical ablation and noise experiments used the pre-Pi expression grammar.
- The Pi-enabled experiment is limited to equation II.3.24.
- The standard GP baseline is this project's implementation, not an established external symbolic regression package.
- Numerical validation and test sets can still contain expressions that fit poorly or fail outside the tested domain.
- Repair protects only identified invalid conditions and evaluation samples; unseen inputs are not guaranteed.
- Random seeds and implementation details may affect discovery results.
- Statistical conclusions are limited by small run counts and no correction for multiple comparisons.
- Test metrics should not be used for model selection; validation metrics are used for that purpose.

## Public API

### Main GP Entry Point

```python
from src.vrc_gp.gp.algorithm import genetic_programming
```

Key parameters include:

- `population_size`
- `generations`
- `max_depth`
- `use_repair`
- `crossover_rate`
- `mutation_rate`
- `tournament_size`
- `random_seed`
- `complexity_weight`
- `constant_optimization_rate`
- `constant_optimization_iterations`

### Expression Types

```python
from src.vrc_gp.expression import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    ExpressionTree,
    evaluate,
)
```

### Repair and Optimization

```python
from src.vrc_gp.expression.repair import repair_expression
from src.vrc_gp.gp.constant_optimization import optimize_constants
from src.vrc_gp.gp.fitness import calculate_rmse, calculate_fitness
```

## Reproducibility

- Fixed dataset split seed: `42`
- Repeated experiment seeds: `7`, `21`, `42`
- Search subset size: `2,000` samples
- Typical benchmark configuration: population `40`, generations `20`, maximum depth `3`
- Statistical permutation seed: `42`
- Statistical resamples: `100,000`

For exact benchmark behavior, consult each script and the files in `results/EXPERIMENT_CONFIG.md` and `results/phase6_analysis/`.