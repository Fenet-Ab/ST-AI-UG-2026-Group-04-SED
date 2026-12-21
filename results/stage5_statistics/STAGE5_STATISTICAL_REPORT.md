# Stage 5 — Statistical Comparison

This analysis uses the existing 720 successful Stage 4 experiment records. No new experiments were run.

## 1. Experimental design

- Four methods.
- Six Feynman equations.
- Thirty random seeds per equation and method.
- 180 paired observations per method comparison.
- Four metrics: test NRMSE, test NMSE, tree size and tree depth.

## 2. Statistical procedure

Pairwise comparisons use two-sided permutation-based Wilcoxon signed-rank tests with 100,000 resamples and random seed 42. Pairing is performed by dataset and seed. Holm correction is applied separately to the six method comparisons within each metric. Statistical significance is assessed at adjusted p < 0.05.

The matched-pairs rank-biserial effect size is positive when method A tends to have higher (worse) values than method B, and negative when method A tends to have lower (better) values. Zero differences are excluded from the signed-rank calculation but included in win/tie/loss counts.

The four metrics are analyzed separately. Holm correction controls the family-wise error rate within each metric's six pairwise comparisons, not across all 24 tests.

## 3. Descriptive method summary

| method          |   test_nrmse_mean |   test_nrmse_std |   test_nrmse_median |   test_nmse_mean |   test_nmse_std |   test_nmse_median |   tree_size_mean |   tree_size_std |   tree_size_median |   tree_depth_mean |   tree_depth_std |   tree_depth_median |
|:----------------|------------------:|-----------------:|--------------------:|-----------------:|----------------:|-------------------:|-----------------:|----------------:|-------------------:|------------------:|-----------------:|--------------------:|
| Full VRC-GP     |          0.261247 |         0.266304 |            0.240196 |         0.138774 |        0.253148 |           0.057694 |         6.394444 |        2.966286 |           5.000000 |          2.244444 |         0.788338 |            2.000000 |
| GP + Complexity |          0.275297 |         0.294515 |            0.240196 |         0.162046 |        0.312429 |           0.057694 |         6.405556 |        3.002229 |           5.000000 |          2.222222 |         0.787866 |            2.000000 |
| GP + Repair     |          0.260363 |         0.279035 |            0.240196 |         0.145217 |        0.285528 |           0.057694 |         7.494444 |        3.619465 |           7.000000 |          2.361111 |         0.789342 |            3.000000 |
| Vanilla GP      |          0.253785 |         0.277737 |            0.234542 |         0.141116 |        0.298357 |           0.055014 |         7.400000 |        3.528970 |           7.000000 |          2.366667 |         0.768805 |            3.000000 |

## 4. Pairwise statistical tests

| metric     | method_a        | method_b        |   paired_runs |   method_a_mean |   method_b_mean |   mean_difference_a_minus_b |   median_difference_a_minus_b |   method_a_wins |   ties |   method_b_wins |   wilcoxon_statistic |   rank_biserial_effect |   p_value | test_note                                    |   holm_adjusted_p | significant_at_0_05   |
|:-----------|:----------------|:----------------|--------------:|----------------:|----------------:|----------------------------:|------------------------------:|----------------:|-------:|----------------:|---------------------:|-----------------------:|----------:|:---------------------------------------------|------------------:|:----------------------|
| test_nrmse | Full VRC-GP     | GP + Complexity |           180 |        0.261247 |        0.275297 |                   -0.014051 |                      0.000000 |              16 |    146 |              18 |           263.000000 |              -0.115966 |  0.563114 | Permutation-based Wilcoxon signed-rank test. |          1.000000 | False                 |
| test_nrmse | Full VRC-GP     | GP + Repair     |           180 |        0.261247 |        0.260363 |                    0.000884 |                      0.000000 |              43 |     90 |              47 |          1851.000000 |               0.095971 |  0.430636 | Permutation-based Wilcoxon signed-rank test. |          1.000000 | False                 |
| test_nrmse | Full VRC-GP     | Vanilla GP      |           180 |        0.261247 |        0.253785 |                    0.007462 |                      0.000000 |              40 |     87 |              53 |          1809.000000 |               0.172272 |  0.150898 | Permutation-based Wilcoxon signed-rank test. |          0.754492 | False                 |
| test_nrmse | GP + Complexity | GP + Repair     |           180 |        0.275297 |        0.260363 |                    0.014934 |                      0.000000 |              42 |     87 |              51 |          1902.000000 |               0.129719 |  0.275217 | Permutation-based Wilcoxon signed-rank test. |          1.000000 | False                 |
| test_nrmse | GP + Complexity | Vanilla GP      |           180 |        0.275297 |        0.253785 |                    0.021513 |                      0.000000 |              33 |     93 |              54 |          1358.000000 |               0.290491 |  0.018040 | Permutation-based Wilcoxon signed-rank test. |          0.108239 | False                 |
| test_nrmse | GP + Repair     | Vanilla GP      |           180 |        0.260363 |        0.253785 |                    0.006578 |                      0.000000 |              16 |    140 |              24 |           324.000000 |               0.209756 |  0.253877 | Permutation-based Wilcoxon signed-rank test. |          1.000000 | False                 |
| test_nmse  | Full VRC-GP     | GP + Complexity |           180 |        0.138774 |        0.162046 |                   -0.023272 |                      0.000000 |              16 |    146 |              18 |           263.000000 |              -0.115966 |  0.564754 | Permutation-based Wilcoxon signed-rank test. |          0.972630 | False                 |
| test_nmse  | Full VRC-GP     | GP + Repair     |           180 |        0.138774 |        0.145217 |                   -0.006443 |                      0.000000 |              44 |     89 |              47 |          1905.000000 |               0.089823 |  0.459275 | Permutation-based Wilcoxon signed-rank test. |          0.972630 | False                 |
| test_nmse  | Full VRC-GP     | Vanilla GP      |           180 |        0.138774 |        0.141116 |                   -0.002342 |                      0.000000 |              41 |     86 |              53 |          1803.000000 |               0.192385 |  0.106439 | Permutation-based Wilcoxon signed-rank test. |          0.532195 | False                 |
| test_nmse  | GP + Complexity | GP + Repair     |           180 |        0.162046 |        0.145217 |                    0.016829 |                      0.000000 |              43 |     86 |              51 |          1931.000000 |               0.135050 |  0.252737 | Permutation-based Wilcoxon signed-rank test. |          0.972630 | False                 |
| test_nmse  | GP + Complexity | Vanilla GP      |           180 |        0.162046 |        0.141116 |                    0.020930 |                      0.000000 |              34 |     92 |              54 |          1338.000000 |               0.316650 |  0.009360 | Permutation-based Wilcoxon signed-rank test. |          0.056159 | False                 |
| test_nmse  | GP + Repair     | Vanilla GP      |           180 |        0.145217 |        0.141116 |                    0.004101 |                      0.000000 |              16 |    140 |              24 |           322.000000 |               0.214634 |  0.243158 | Permutation-based Wilcoxon signed-rank test. |          0.972630 | False                 |
| tree_size  | Full VRC-GP     | GP + Complexity |           180 |        6.394444 |        6.405556 |                   -0.011111 |                      0.000000 |              14 |    154 |              12 |           163.500000 |              -0.068376 |  0.767472 | Permutation-based Wilcoxon signed-rank test. |          0.786832 | False                 |
| tree_size  | Full VRC-GP     | GP + Repair     |           180 |        6.394444 |        7.494444 |                   -1.100000 |                      0.000000 |              61 |    105 |              14 |           429.000000 |              -0.698947 |  0.000020 | Permutation-based Wilcoxon signed-rank test. |          0.000120 | True                  |
| tree_size  | Full VRC-GP     | Vanilla GP      |           180 |        6.394444 |        7.400000 |                   -1.005556 |                      0.000000 |              64 |     99 |              17 |           691.000000 |              -0.583860 |  0.000040 | Permutation-based Wilcoxon signed-rank test. |          0.000120 | True                  |
| tree_size  | GP + Complexity | GP + Repair     |           180 |        6.405556 |        7.494444 |                   -1.088889 |                      0.000000 |              62 |    105 |              13 |           475.000000 |              -0.666667 |  0.000020 | Permutation-based Wilcoxon signed-rank test. |          0.000120 | True                  |
| tree_size  | GP + Complexity | Vanilla GP      |           180 |        6.405556 |        7.400000 |                   -0.994444 |                      0.000000 |              58 |    108 |              14 |           424.500000 |              -0.676941 |  0.000020 | Permutation-based Wilcoxon signed-rank test. |          0.000120 | True                  |
| tree_size  | GP + Repair     | Vanilla GP      |           180 |        7.494444 |        7.400000 |                    0.094444 |                      0.000000 |              11 |    148 |              21 |           218.000000 |               0.174242 |  0.393416 | Permutation-based Wilcoxon signed-rank test. |          0.786832 | False                 |
| tree_depth | Full VRC-GP     | GP + Complexity |           180 |        2.244444 |        2.222222 |                    0.022222 |                      0.000000 |               7 |    164 |               9 |            54.500000 |               0.198529 |  0.536055 | Permutation-based Wilcoxon signed-rank test. |          1.000000 | False                 |
| tree_depth | Full VRC-GP     | GP + Repair     |           180 |        2.244444 |        2.361111 |                   -0.116667 |                      0.000000 |              23 |    152 |               5 |            65.000000 |              -0.679803 |  0.000560 | Permutation-based Wilcoxon signed-rank test. |          0.002800 | True                  |
| tree_depth | Full VRC-GP     | Vanilla GP      |           180 |        2.244444 |        2.366667 |                   -0.122222 |                      0.000000 |              24 |    149 |               7 |            94.500000 |              -0.618952 |  0.001180 | Permutation-based Wilcoxon signed-rank test. |          0.003540 | True                  |
| tree_depth | GP + Complexity | GP + Repair     |           180 |        2.222222 |        2.361111 |                   -0.138889 |                      0.000000 |              26 |    148 |               6 |            94.000000 |              -0.643939 |  0.000580 | Permutation-based Wilcoxon signed-rank test. |          0.002800 | True                  |
| tree_depth | GP + Complexity | Vanilla GP      |           180 |        2.222222 |        2.366667 |                   -0.144444 |                      0.000000 |              24 |    152 |               4 |            46.000000 |              -0.773399 |  0.000060 | Permutation-based Wilcoxon signed-rank test. |          0.000360 | True                  |
| tree_depth | GP + Repair     | Vanilla GP      |           180 |        2.361111 |        2.366667 |                   -0.005556 |                      0.000000 |               5 |    169 |               6 |            30.000000 |              -0.090909 |  0.721053 | Permutation-based Wilcoxon signed-rank test. |          1.000000 | False                 |

## 5. Main findings

### 5.1 Predictive accuracy

No pairwise comparison showed a statistically significant difference in test NRMSE or test NMSE after Holm correction (adjusted p > 0.05). Therefore, these experiments do not provide sufficient statistical evidence that Full VRC-GP improves predictive accuracy over the other methods.

### 5.2 Expression-tree size

Full VRC-GP and GP + Complexity produced significantly smaller expression trees than GP + Repair and Vanilla GP after Holm correction (adjusted p < 0.05). No significant difference was found between Full VRC-GP and GP + Complexity, or between GP + Repair and Vanilla GP. This supports the effectiveness of complexity-aware fitness in controlling expression-tree size.

### 5.3 Expression-tree depth

Full VRC-GP and GP + Complexity produced significantly shallower trees than GP + Repair and Vanilla GP after Holm correction. No significant difference was found within either pair of methods. This provides further evidence that complexity-aware fitness controls the structural complexity of discovered expressions.

## 6. Overall conclusion

The results support a structural benefit of complexity-aware fitness: both complexity-aware methods produced significantly smaller and shallower symbolic expressions than methods without complexity control. However, this structural benefit did not translate into a statistically significant improvement in predictive accuracy in the evaluated experiments.

The comparisons pool six Feynman equations. Consequently, the overall findings should not be interpreted as evidence that the same effects occur on every individual equation. Dataset-specific analysis would be needed to examine equation-level differences.

## 7. Interpretation guidance

Statistical significance indicates evidence of a paired difference, not necessarily practical importance. Interpret adjusted p-values alongside mean and median paired differences, win/tie/loss counts, and effect sizes. Lower values are better for all four metrics. The rank-biserial effect size describes the direction and magnitude of paired rank differences.
