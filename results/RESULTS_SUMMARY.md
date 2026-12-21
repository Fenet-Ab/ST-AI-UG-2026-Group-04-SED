# Experimental Results Summary

## 1. Overview

The experiments evaluate the proposed Validity-Repair and Complexity-Aware Genetic Programming (VRC-GP) framework for symbolic equation discovery.

The evaluation uses six selected equations from the Feynman physics benchmark.

The main comparisons include:

1. Full VRC-GP against Standard GP.
2. Ablation experiments to examine individual components.
3. Noise experiments to examine performance under noisy training data.
4. A focused experiment after adding the fixed Pi terminal.

## 2. Historical Ablation Results

The following table reports the historical aggregate ablation results.

These experiments were conducted before the Pi terminal was added.

| Method | Runs | Mean Test NRMSE | Mean Tree Size | Mean Runtime (seconds) |
|---|---:|---:|---:|---:|
| Full VRC-GP | 18 | 0.149185 | 7.00 | 0.2630 |
| Standard GP | 18 | 0.339039 | 7.28 | 0.0884 |
| Ablation - No Repair | 18 | 0.163136 | 6.39 | 0.2112 |
| Ablation - No Complexity | 18 | 0.154889 | 8.33 | 0.2698 |
| Ablation - No Constant Optimization | 18 | 0.316781 | 6.56 | 0.1174 |

### Observations

- Full VRC-GP achieved the lowest aggregate mean test NRMSE among the five methods in this historical experiment.
- Full VRC-GP performed better on average than the Standard GP baseline.
- Removing constant optimization resulted in a substantial increase in mean test NRMSE.
- Removing the complexity penalty produced larger average expression trees.
- Removing repair produced a relatively small change in aggregate prediction error.

The results suggest that numerical constant optimization contributes meaningfully to predictive performance in these experiments.

The effect of complexity control is better understood as a trade-off between prediction error and expression size.

The repair component is implemented, but these aggregate results alone do not demonstrate a large improvement in prediction accuracy due to repair.

## 3. Historical Noise Experiment

The following table reports mean test NRMSE evaluated on clean targets after adding Gaussian noise to training targets.

| Training Noise | Full VRC-GP | Standard GP |
|---|---:|---:|
| 1% | 0.149210 | 0.312719 |
| 5% | 0.128852 | 0.338471 |
| 10% | 0.149105 | 0.339039 |

### Observations

- Full VRC-GP achieved lower aggregate mean test NRMSE than Standard GP at all three tested noise levels.
- The results do not show a monotonic relationship between increasing noise and prediction error.
- These findings are limited to the selected equations, tested seeds, noise settings, and implementation configuration.

They should not be interpreted as proof of universal noise robustness.

## 4. Pi-Enabled Experiment

A fixed Pi terminal was added to the expression grammar.

A focused experiment was conducted on Feynman equation II.3.24.

| Method | Mean Test NRMSE |
|---|---:|
| Full VRC-GP | 0.369865 |
| Standard GP | 0.278307 |

### Observations

- Standard GP achieved a lower aggregate mean test NRMSE in this focused experiment.
- Full VRC-GP produced highly accurate approximate expressions in some runs, but its results varied across random seeds and noise levels.
- The addition of the Pi terminal did not guarantee exact symbolic recovery.
- This experiment used noisy training targets and should not be interpreted as a clean-data comparison.

The results demonstrate that adding a useful mathematical terminal does not automatically guarantee better search performance.

## 5. Statistical Comparison

Paired two-sided permutation-based Wilcoxon signed-rank tests were conducted to compare Full VRC-GP and Standard GP. Each test used 100,000 resamples and a fixed random seed of 42.

| Experiment | Training Noise | Paired Runs (n) | Full VRC-GP Mean NRMSE | Standard GP Mean NRMSE | p-value |
|---|---:|---:|---:|---:|---:|
| Historical ablation | N/A | 18 | 0.149185 | 0.339039 | 0.203538 |
| Historical noise | 1% | 18 | 0.149210 | 0.312719 | 0.229298 |
| Historical noise | 5% | 18 | 0.128852 | 0.338471 | 0.092779 |
| Historical noise | 10% | 18 | 0.149105 | 0.339039 | 0.203538 |
| Pi-enabled | 1% | 3 | 0.317063 | 0.278307 | 1.000000 |
| Pi-enabled | 5% | 3 | 0.317217 | 0.278307 | 1.000000 |
| Pi-enabled | 10% | 3 | 0.475314 | 0.278307 | 0.500000 |

### Interpretation

- All seven comparisons produced p-values greater than 0.05.
- Full VRC-GP achieved lower mean NRMSE in the historical comparisons, but the tests did not establish a statistically significant difference from Standard GP.
- The 5% historical noise comparison had the smallest p-value (0.092779), but it did not reach the 0.05 significance threshold.
- Standard GP achieved lower mean NRMSE in the Pi-enabled experiment at all three noise levels.
- The Pi-enabled comparisons had only three paired runs per noise level, limiting the strength of statistical conclusions.

These results do not establish statistical superiority or equivalence between the methods. They should be interpreted alongside the aggregate metrics, expression complexity, runtime, and experimental limitations.

The comparisons are exploratory, and no multiple-comparison correction was applied.

## 6. Symbolic Recovery

The project includes a symbolic recovery analysis file:

`symbolic_recovery_analysis.csv`

It records exact symbolic recovery and numerical equivalence checks for earlier experiment results.

This analysis predates the addition of the Pi terminal. Therefore, its results should be reported separately from the newer Pi-enabled experiment.

Exact symbolic recovery and low prediction error are different evaluation criteria. An expression may predict accurately on sampled data without being algebraically equivalent to the target equation.

## 7. Overall Discussion

The historical experiments provide evidence that the proposed VRC-GP implementation can discover useful mathematical expressions and achieve lower aggregate prediction error than the implemented Standard GP baseline under the tested conditions.

The ablation results particularly indicate the importance of numerical constant optimization in the selected experiments.

The complexity penalty also influences the size of discovered expressions, supporting the goal of balancing prediction accuracy and expression simplicity.

Validity repair is implemented as a framework component. However, its independent contribution to prediction accuracy requires cautious interpretation because the observed repair effect was limited in the historical aggregate results.

The Pi-enabled experiment produced mixed outcomes, emphasizing that symbolic regression performance depends on the expression grammar, search process, random seed, and problem characteristics.

The statistical comparisons did not establish significant differences between Full VRC-GP and Standard GP. Therefore, the observed differences in mean performance should be interpreted as experimental trends rather than statistically confirmed improvements.

## 8. Limitations

The following limitations should be considered:

1. Only six selected equations from the Feynman benchmark were evaluated.
2. The historical ablation and noise experiments used the earlier grammar without the Pi terminal.
3. The Pi-enabled experiment covered only equation II.3.24.
4. The Pi-enabled experiment used noisy training targets.
5. The experiments compare VRC-GP with the project's own Standard GP baseline; they do not establish superiority over established external symbolic regression systems.
6. Repair checks are based on the available expression structure and, for division, supplied evaluation samples. They do not guarantee validity for every possible unseen input.
7. The Pi-enabled experiment used only three random seeds per noise level, limiting the strength of its statistical comparisons.
8. The statistical comparisons did not reach the 0.05 significance threshold. No multiple-comparison correction was applied.
9. The experimental findings are based on the tested configurations and random seeds and should not be generalized to all symbolic regression problems.

## 9. Conclusion

The experiments demonstrate a working implementation of the proposed VRC-GP framework and provide initial empirical evidence of its performance on six selected Feynman equations.

The historical ablation and noise experiments show promising average results against the implemented Standard GP baseline. The Pi-enabled experiment also reveals that performance is not uniformly better across all settings.

The statistical comparisons did not establish statistically significant differences between the methods. Consequently, the results support further investigation rather than a claim of proven superiority.

The findings support further investigation of validity repair, complexity-aware search, and numerical constant optimization in genetic programming-based symbolic equation discovery.
