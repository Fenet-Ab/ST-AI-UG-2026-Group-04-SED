# Step 9 — Statistical Analysis, Tables, Pareto & Big-O Report

- **Benchmark results source:** `/home/fenet/Documents/symbolic-equation-discovery/results/submission_nguyen/baseline_results.csv`
- **Symbolic recovery source:** `not provided`
- **Ablation source:** `/home/fenet/Documents/symbolic-equation-discovery/results/four_way_ablation_stage4.csv`
- **Pairing keys:** `['benchmark', 'equation', 'noise_sigma', 'seed']`
- **Complete paired blocks:** **1080** / 1080 distinct blocks (excluded incomplete: 0)
- **Holm family size per metric:** **10** pairwise comparisons
- **All automated checks passed:** **YES**

## 1. Main Comparison Table (mean ± std, paired blocks)

| Method | Paired Runs | Exact Rec (%) | Num Rec 1e-6 (%) | Test NMSE (mean ± std) | Test NRMSE (mean ± std) | Node Count (mean ± std) | Tree Depth (mean ± std) | Runtime s (mean ± std) | Mean Evals | Within Budget (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full VRC-GP | 1080 | N/A | N/A | 0.1910 ± 0.2440 | 0.3491 ± 0.2630 | 8.19 ± 5.94 | 3.17 ± 1.74 | 3.562 ± 1.451 | 1000.0 | 100.0% |
| Parsimony Pressure GP | 1080 | N/A | N/A | 0.2185 ± 0.2852 | 0.3782 ± 0.2748 | 6.15 ± 4.14 | 2.78 ± 1.68 | 3.491 ± 1.672 | 1000.0 | 100.0% |
| Standard GP | 1080 | N/A | N/A | 0.1978 ± 0.4436 | 0.3353 ± 0.2923 | 9.26 ± 6.01 | 3.70 ± 1.64 | 4.877 ± 2.691 | 1000.0 | 100.0% |
| gplearn | 1080 | N/A | N/A | 0.3045 ± 0.4013 | 0.4375 ± 0.3365 | 21.84 ± 27.83 | 5.33 ± 4.95 | 0.454 ± 0.083 | 1000.0 | 100.0% |
| PySR | 1080 | N/A | N/A | 0.2106 ± 0.2407 | 0.3839 ± 0.2516 | 7.04 ± 4.92 | N/A | 0.355 ± 2.328 | 955.1 | 100.0% |

## 2. Four-Row Ablation Table

Paired blocks: **180** per method across `['dataset', 'seed']`.

| Method | Runs | Exact Rec (%) | Num Rec 1e-6 (%) | Test NMSE (mean ± std) | Test NRMSE (mean ± std) | Node Count (mean ± std) | Tree Depth (mean ± std) | Invalid Before (%) | Invalid After (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla GP | 180 | 33.9% | 33.9% | 0.1411 ± 0.2984 | 0.2538 ± 0.2777 | 7.40 ± 3.53 | 2.37 ± 0.77 | 0.55% | 0.55% |
| GP + Repair | 180 | 33.9% | 33.9% | 0.1452 ± 0.2855 | 0.2604 ± 0.2790 | 7.49 ± 3.62 | 2.36 ± 0.79 | 0.46% | 0.18% |
| GP + Complexity | 180 | 33.3% | 33.3% | 0.1620 ± 0.3124 | 0.2753 ± 0.2945 | 6.41 ± 3.00 | 2.22 ± 0.79 | 0.55% | 0.55% |
| Full VRC-GP | 180 | 33.3% | 33.3% | 0.1388 ± 0.2531 | 0.2612 ± 0.2663 | 6.39 ± 2.97 | 2.24 ± 0.79 | 0.45% | 0.18% |

## 3. Win / Tie / Loss Tables (Row vs Column; lower is better)

### `test_nmse`

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn | PySR |
| --- | --- | --- | --- | --- | --- |
| Full VRC-GP | - | 538/152/390 | 441/125/514 | 611/0/469 | 563/56/461 |
| Parsimony Pressure GP | 390/152/538 | - | 294/247/539 | 546/3/531 | 508/63/509 |
| Standard GP | 514/125/441 | 539/247/294 | - | 627/6/447 | 594/65/421 |
| gplearn | 469/0/611 | 531/3/546 | 447/6/627 | - | 497/2/581 |
| PySR | 461/56/563 | 509/63/508 | 421/65/594 | 581/2/497 | - |

### `test_nrmse`

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn | PySR |
| --- | --- | --- | --- | --- | --- |
| Full VRC-GP | - | 538/152/390 | 441/125/514 | 611/0/469 | 563/56/461 |
| Parsimony Pressure GP | 390/152/538 | - | 294/247/539 | 546/3/531 | 508/63/509 |
| Standard GP | 514/125/441 | 539/247/294 | - | 627/6/447 | 594/65/421 |
| gplearn | 469/0/611 | 531/3/546 | 447/6/627 | - | 497/2/581 |
| PySR | 461/56/563 | 509/63/508 | 421/65/594 | 581/2/497 | - |

### `node_count`

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn | PySR |
| --- | --- | --- | --- | --- | --- |
| Full VRC-GP | - | 330/199/551 | 531/178/371 | 673/57/350 | 426/111/543 |
| Parsimony Pressure GP | 551/199/330 | - | 642/265/173 | 744/41/295 | 520/135/425 |
| Standard GP | 371/178/531 | 173/265/642 | - | 645/54/381 | 361/116/603 |
| gplearn | 350/57/673 | 295/41/744 | 381/54/645 | - | 285/84/711 |
| PySR | 543/111/426 | 425/135/520 | 603/116/361 | 711/84/285 | - |

### `runtime_seconds`

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn | PySR |
| --- | --- | --- | --- | --- | --- |
| Full VRC-GP | - | 470/0/610 | 727/0/353 | 0/0/1080 | 11/0/1069 |
| Parsimony Pressure GP | 610/0/470 | - | 843/0/237 | 0/0/1080 | 11/0/1069 |
| Standard GP | 353/0/727 | 237/0/843 | - | 0/0/1080 | 11/0/1069 |
| gplearn | 1080/0/0 | 1080/0/0 | 1080/0/0 | - | 13/0/1067 |
| PySR | 1069/0/11 | 1069/0/11 | 1069/0/11 | 1067/0/13 | - |

## 4. Paired Wilcoxon Signed-Rank + Holm Correction

Lower is better for all metrics. Negative `rank_biserial_effect` indicates `method_a` tends to be lower (better) than `method_b`. Holm adjustment is applied separately to all C(K,2) comparisons within each metric family.

| metric | method_a | method_b | paired_runs | mean_diff_a_minus_b | wins_a | ties | losses_a | rank_biserial_effect | p_value | holm_adjusted_p | significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_nmse | Full VRC-GP | Parsimony Pressure GP | 1080 | -0.0274862 | 538 | 152 | 390 | -0.153776 | 4.94989e-05 | 0.000247495 | True |
| test_nmse | Full VRC-GP | Standard GP | 1080 | -0.00679019 | 441 | 125 | 514 | 0.0964227 | 0.0098451 | 0.0196902 | True |
| test_nmse | Full VRC-GP | gplearn | 1080 | -0.11355 | 611 | 0 | 469 | -0.236492 | 1.6706e-11 | 1.33648e-10 | True |
| test_nmse | Full VRC-GP | PySR | 1080 | -0.0195897 | 563 | 56 | 461 | -0.124642 | 0.000550257 | 0.00165077 | True |
| test_nmse | Parsimony Pressure GP | Standard GP | 1080 | 0.020696 | 294 | 247 | 539 | 0.313072 | 4.973e-15 | 4.4757e-14 | True |
| test_nmse | Parsimony Pressure GP | gplearn | 1080 | -0.0860639 | 546 | 3 | 531 | -0.140025 | 6.87493e-05 | 0.000274997 | True |
| test_nmse | Parsimony Pressure GP | PySR | 1080 | 0.00789651 | 508 | 63 | 509 | -0.01201 | 0.740061 | 0.740061 | False |
| test_nmse | Standard GP | gplearn | 1080 | -0.10676 | 627 | 6 | 447 | -0.309563 | 1.52432e-18 | 1.52432e-17 | True |
| test_nmse | Standard GP | PySR | 1080 | -0.0127995 | 594 | 65 | 421 | -0.226302 | 4.22743e-10 | 2.9592e-09 | True |
| test_nmse | gplearn | PySR | 1080 | 0.0939604 | 497 | 2 | 581 | 0.160248 | 5.17511e-06 | 3.10507e-05 | True |
| test_nrmse | Full VRC-GP | Parsimony Pressure GP | 1080 | -0.0290901 | 538 | 152 | 390 | -0.144158 | 0.000142283 | 0.000853699 | True |
| test_nrmse | Full VRC-GP | Standard GP | 1080 | 0.0138428 | 441 | 125 | 514 | 0.105597 | 0.00470129 | 0.00940257 | True |
| test_nrmse | Full VRC-GP | gplearn | 1080 | -0.0884122 | 611 | 0 | 469 | -0.207188 | 3.67832e-09 | 2.57483e-08 | True |
| test_nrmse | Full VRC-GP | PySR | 1080 | -0.0347459 | 563 | 56 | 461 | -0.134848 | 0.000185551 | 0.000927753 | True |
| test_nrmse | Parsimony Pressure GP | Standard GP | 1080 | 0.042933 | 294 | 247 | 539 | 0.334686 | 5.86006e-17 | 5.27406e-16 | True |
| test_nrmse | Parsimony Pressure GP | gplearn | 1080 | -0.0593221 | 546 | 3 | 531 | -0.116976 | 0.000883086 | 0.00340598 | True |
| test_nrmse | Parsimony Pressure GP | PySR | 1080 | -0.0056558 | 508 | 63 | 509 | -0.0166308 | 0.645931 | 0.645931 | False |
| test_nrmse | Standard GP | gplearn | 1080 | -0.102255 | 627 | 6 | 447 | -0.30199 | 1.00941e-17 | 1.00941e-16 | True |
| test_nrmse | Standard GP | PySR | 1080 | -0.0485888 | 594 | 65 | 421 | -0.240852 | 2.99289e-11 | 2.39432e-10 | True |
| test_nrmse | gplearn | PySR | 1080 | 0.0536663 | 497 | 2 | 581 | 0.117279 | 0.000851496 | 0.00340598 | True |
| node_count | Full VRC-GP | Parsimony Pressure GP | 1080 | 2.03981 | 330 | 199 | 551 | 0.374327 | 5.5155e-22 | 2.60452e-21 | True |
| node_count | Full VRC-GP | Standard GP | 1080 | -1.06759 | 531 | 178 | 371 | -0.213788 | 2.57535e-08 | 7.72605e-08 | True |
| node_count | Full VRC-GP | gplearn | 1080 | -13.6417 | 673 | 57 | 350 | -0.536878 | 4.30131e-50 | 3.01092e-49 | True |
| node_count | Full VRC-GP | PySR | 1080 | 1.15093 | 426 | 111 | 543 | 0.163772 | 9.82526e-06 | 1.96505e-05 | True |
| node_count | Parsimony Pressure GP | Standard GP | 1080 | -3.10741 | 642 | 265 | 173 | -0.670402 | 6.90298e-62 | 5.52239e-61 | True |
| node_count | Parsimony Pressure GP | gplearn | 1080 | -15.6815 | 744 | 41 | 295 | -0.661538 | 2.91651e-76 | 2.91651e-75 | True |
| node_count | Parsimony Pressure GP | PySR | 1080 | -0.888889 | 520 | 135 | 425 | -0.154164 | 3.92709e-05 | 3.92709e-05 | True |
| node_count | Standard GP | gplearn | 1080 | -12.5741 | 645 | 54 | 381 | -0.45749 | 5.97039e-37 | 3.58223e-36 | True |
| node_count | Standard GP | PySR | 1080 | 2.21852 | 361 | 116 | 603 | 0.358225 | 5.20903e-22 | 2.60452e-21 | True |
| node_count | gplearn | PySR | 1080 | 14.7926 | 285 | 84 | 711 | 0.612909 | 4.58229e-63 | 4.12407e-62 | True |
| runtime_seconds | Full VRC-GP | Parsimony Pressure GP | 1080 | 0.0710468 | 470 | 0 | 610 | 0.0813616 | 0.0205514 | 0.0205514 | True |
| runtime_seconds | Full VRC-GP | Standard GP | 1080 | -1.31528 | 727 | 0 | 353 | -0.535286 | 1.97718e-52 | 3.95435e-52 | True |
| runtime_seconds | Full VRC-GP | gplearn | 1080 | 3.10737 | 0 | 0 | 1080 | 1 | 2.99506e-178 | 2.99506e-177 | True |
| runtime_seconds | Full VRC-GP | PySR | 1080 | 3.20618 | 11 | 0 | 1069 | 0.959485 | 2.91234e-164 | 1.71966e-163 | True |
| runtime_seconds | Parsimony Pressure GP | Standard GP | 1080 | -1.38632 | 843 | 0 | 237 | -0.691435 | 3.00868e-86 | 9.02605e-86 | True |
| runtime_seconds | Parsimony Pressure GP | gplearn | 1080 | 3.03633 | 0 | 0 | 1080 | 1 | 2.99506e-178 | 2.99506e-177 | True |
| runtime_seconds | Parsimony Pressure GP | PySR | 1080 | 3.13514 | 11 | 0 | 1069 | 0.959506 | 2.8661e-164 | 1.71966e-163 | True |
| runtime_seconds | Standard GP | gplearn | 1080 | 4.42265 | 0 | 0 | 1080 | 1 | 2.99506e-178 | 2.99506e-177 | True |
| runtime_seconds | Standard GP | PySR | 1080 | 4.52146 | 11 | 0 | 1069 | 0.959797 | 2.28455e-164 | 1.59919e-163 | True |
| runtime_seconds | gplearn | PySR | 1080 | 0.0988126 | 13 | 0 | 1067 | 0.959475 | 2.93574e-164 | 1.71966e-163 | True |

## 5. Per-Generation Runtime vs. Theoretical Big-O

- Generation rows analyzed: **98,168**
- Unique training sample sizes (`N`): `[7000]`
- Tree size range (`S`): `1 .. 41`
- Binned `O(N·S)` OLS fit: `mean_T = 0.05030 + 1.640e-06 * (N * S)` (**R² = 0.8021**)
- Empirical log-log fit (`log(T) = a + beta*log(S) [N constant]`): `alpha_N = None`, `beta_S = 0.49538191530451836`, `R² = 0.2736054039857224`

| scope | model | n_observations | n_unique_N | n_unique_S | intercept | coef_NS | coef_S | alpha_N | beta_S | r2 | rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_methods | T = c0 + c1*(N*S) | 98168 | 1 | 40 | 0.0490954 | 1.6094e-06 | N/A | N/A | N/A | 0.347641 | 0.088766 |
| all_methods_binned | mean_T(N,S) = c0 + c1*(N*S) | 40 | 1 | 40 | 0.0503002 | 1.64025e-06 | N/A | N/A | N/A | 0.80208 | 0.0667436 |
| all_methods | T = c0 + c1*(N*S) + c2*S | 98168 | 1 | 40 | 0.0490954 | 1.6094e-06 | 2.29916e-10 | N/A | N/A | 0.347641 | 0.088766 |
| all_methods_loglog | log(T) = a + beta*log(S) [N constant] | 98168 | 1 | 40 | -3.12548 | N/A | N/A | N/A | 0.495382 | 0.273605 | 0.732356 |
| Full VRC-GP | T = c0 + c1*(N*S) | 24728 | 1 | 36 | 0.0611672 | 1.914e-06 | N/A | N/A | N/A | 0.371907 | 0.0978758 |
| Parsimony Pressure GP | T = c0 + c1*(N*S) | 36720 | 1 | 33 | 0.0436073 | 1.44652e-06 | N/A | N/A | N/A | 0.466052 | 0.0478785 |
| Standard GP | T = c0 + c1*(N*S) | 36720 | 1 | 40 | 0.0479522 | 1.53271e-06 | N/A | N/A | N/A | 0.29796 | 0.10762 |

## 6. Automated Verification Summary

- **Pairing check:** `PASS` (duplicates=0, identical_keys=True, pairwise_counts_ok=True)
- **Holm correction check:** `PASS` (family_size=10)
- **Raw-file reconciliation:** `PASS` (main_max_diff=0.00e+00, wtl_sums_ok=True, ablation_4row_ok=True)

## 7. Generated Figures

- `pareto_nmse_vs_nodes.png`
- `pareto_nrmse_vs_runtime.png`
- `pareto_ablation_nmse_vs_nodes.png`
- `big_o_scaling.png`
