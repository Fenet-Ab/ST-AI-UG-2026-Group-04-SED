# Step 9 — Statistical Analysis, Tables, Pareto & Big-O Report

- **Benchmark results source:** `/home/fenet/Documents/symbolic-equation-discovery/results/full_baseline_benchmark_exact112/baseline_results.csv`
- **Symbolic recovery source:** `not provided`
- **Ablation source:** `/home/fenet/Documents/symbolic-equation-discovery/results/four_way_ablation_stage4.csv`
- **Pairing keys:** `['benchmark', 'equation', 'noise_sigma', 'seed']`
- **Complete paired blocks:** **1770** / 1800 distinct blocks (excluded incomplete: 30)
- **Holm family size per metric:** **6** pairwise comparisons
- **All automated checks passed:** **YES**

## 1. Main Comparison Table (mean ± std, paired blocks)

| Method | Paired Runs | Exact Rec (%) | Num Rec 1e-6 (%) | Test NMSE (mean ± std) | Test NRMSE (mean ± std) | Node Count (mean ± std) | Tree Depth (mean ± std) | Runtime s (mean ± std) | Mean Evals | Within Budget (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full VRC-GP | 1770 | N/A | N/A | 0.4891 ± 0.4216 | 0.5772 ± 0.3950 | 4.46 ± 4.52 | 1.59 ± 1.69 | 2.474 ± 0.965 | 1000.0 | 100.0% |
| Parsimony Pressure GP | 1770 | N/A | N/A | 0.4484 ± 0.4251 | 0.5457 ± 0.3883 | 4.37 ± 3.50 | 1.79 ± 1.60 | 2.689 ± 1.344 | 1000.0 | 100.0% |
| Standard GP | 1770 | N/A | N/A | 0.3738 ± 0.3773 | 0.4924 ± 0.3625 | 7.56 ± 5.60 | 2.92 ± 1.93 | 3.878 ± 2.264 | 1000.0 | 100.0% |
| gplearn | 1770 | N/A | N/A | 0.3939 ± 0.4284 | 0.5204 ± 0.3510 | 34.52 ± 47.77 | 6.44 ± 6.92 | 0.478 ± 0.140 | 970.4 | 100.0% |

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

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn |
| --- | --- | --- | --- | --- |
| Full VRC-GP | - | 621/540/609 | 472/489/809 | 627/284/859 |
| Parsimony Pressure GP | 609/540/621 | - | 372/665/733 | 606/357/807 |
| Standard GP | 809/489/472 | 733/665/372 | - | 728/332/710 |
| gplearn | 859/284/627 | 807/357/606 | 710/332/728 | - |

### `test_nrmse`

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn |
| --- | --- | --- | --- | --- |
| Full VRC-GP | - | 621/540/609 | 472/489/809 | 627/284/859 |
| Parsimony Pressure GP | 609/540/621 | - | 372/665/733 | 606/357/807 |
| Standard GP | 809/489/472 | 733/665/372 | - | 728/332/710 |
| gplearn | 859/284/627 | 807/357/606 | 710/332/728 | - |

### `node_count`

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn |
| --- | --- | --- | --- | --- |
| Full VRC-GP | - | 566/700/504 | 923/570/277 | 1232/381/157 |
| Parsimony Pressure GP | 504/700/566 | - | 856/736/178 | 1182/386/202 |
| Standard GP | 277/570/923 | 178/736/856 | - | 1039/348/383 |
| gplearn | 157/381/1232 | 202/386/1182 | 383/348/1039 | - |

### `tree_depth`

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn |
| --- | --- | --- | --- | --- |
| Full VRC-GP | - | 555/752/463 | 877/693/200 | 1196/398/176 |
| Parsimony Pressure GP | 463/752/555 | - | 777/854/139 | 1082/460/228 |
| Standard GP | 200/693/877 | 139/854/777 | - | 969/389/412 |
| gplearn | 176/398/1196 | 228/460/1082 | 412/389/969 | - |

### `runtime_seconds`

| Method | Full VRC-GP | Parsimony Pressure GP | Standard GP | gplearn |
| --- | --- | --- | --- | --- |
| Full VRC-GP | - | 835/0/935 | 1266/0/504 | 0/0/1770 |
| Parsimony Pressure GP | 935/0/835 | - | 1376/0/394 | 0/0/1770 |
| Standard GP | 504/0/1266 | 394/0/1376 | - | 0/0/1770 |
| gplearn | 1770/0/0 | 1770/0/0 | 1770/0/0 | - |

## 4. Paired Wilcoxon Signed-Rank + Holm Correction

Lower is better for all metrics. Negative `rank_biserial_effect` indicates `method_a` tends to be lower (better) than `method_b`. Holm adjustment is applied separately to all C(K,2) comparisons within each metric family.

| metric | method_a | method_b | paired_runs | mean_diff_a_minus_b | wins_a | ties | losses_a | rank_biserial_effect | p_value | holm_adjusted_p | significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test_nmse | Full VRC-GP | Parsimony Pressure GP | 1770 | 0.0406627 | 621 | 540 | 609 | 0.109444 | 0.000884894 | 0.00176979 | True |
| test_nmse | Full VRC-GP | Standard GP | 1770 | 0.115242 | 472 | 489 | 809 | 0.441406 | 1.25687e-42 | 7.54121e-42 | True |
| test_nmse | Full VRC-GP | gplearn | 1770 | 0.0951919 | 627 | 284 | 859 | 0.283955 | 2.51419e-21 | 1.00568e-20 | True |
| test_nmse | Parsimony Pressure GP | Standard GP | 1770 | 0.0745796 | 372 | 665 | 733 | 0.417008 | 3.24274e-33 | 1.62137e-32 | True |
| test_nmse | Parsimony Pressure GP | gplearn | 1770 | 0.0545292 | 606 | 357 | 807 | 0.231556 | 4.72303e-14 | 1.41691e-13 | True |
| test_nmse | Standard GP | gplearn | 1770 | -0.0200504 | 728 | 332 | 710 | -0.0184905 | 0.543624 | 0.543624 | False |
| test_nrmse | Full VRC-GP | Parsimony Pressure GP | 1770 | 0.0315214 | 621 | 540 | 609 | 0.105272 | 0.00138358 | 0.00276716 | True |
| test_nrmse | Full VRC-GP | Standard GP | 1770 | 0.0847533 | 472 | 489 | 809 | 0.42385 | 1.93707e-39 | 1.16224e-38 | True |
| test_nrmse | Full VRC-GP | gplearn | 1770 | 0.0568164 | 627 | 284 | 859 | 0.214037 | 8.8924e-13 | 3.55696e-12 | True |
| test_nrmse | Parsimony Pressure GP | Standard GP | 1770 | 0.0532319 | 372 | 665 | 733 | 0.40932 | 4.5993e-32 | 2.29965e-31 | True |
| test_nrmse | Parsimony Pressure GP | gplearn | 1770 | 0.025295 | 606 | 357 | 807 | 0.140446 | 4.81127e-06 | 1.44338e-05 | True |
| test_nrmse | Standard GP | gplearn | 1770 | -0.0279369 | 728 | 332 | 710 | -0.089085 | 0.00343232 | 0.00343232 | True |
| node_count | Full VRC-GP | Parsimony Pressure GP | 1770 | 0.0915254 | 566 | 700 | 504 | -0.0185799 | 0.598027 | 0.598027 | False |
| node_count | Full VRC-GP | Standard GP | 1770 | -3.09661 | 923 | 570 | 277 | -0.660314 | 1.49877e-87 | 2.99754e-87 | True |
| node_count | Full VRC-GP | gplearn | 1770 | -30.065 | 1232 | 381 | 157 | -0.90104 | 3.54571e-186 | 2.12743e-185 | True |
| node_count | Parsimony Pressure GP | Standard GP | 1770 | -3.18814 | 856 | 736 | 178 | -0.795025 | 7.81531e-109 | 2.34459e-108 | True |
| node_count | Parsimony Pressure GP | gplearn | 1770 | -30.1565 | 1182 | 386 | 202 | -0.88534 | 4.5207e-179 | 2.26035e-178 | True |
| node_count | Standard GP | gplearn | 1770 | -26.9684 | 1039 | 348 | 383 | -0.734155 | 4.21682e-127 | 1.68673e-126 | True |
| tree_depth | Full VRC-GP | Parsimony Pressure GP | 1770 | -0.200565 | 555 | 752 | 463 | -0.132639 | 0.000223917 | 0.000223917 | True |
| tree_depth | Full VRC-GP | Standard GP | 1770 | -1.32881 | 877 | 693 | 200 | -0.774208 | 1.39969e-108 | 5.59876e-108 | True |
| tree_depth | Full VRC-GP | gplearn | 1770 | -4.84746 | 1196 | 398 | 176 | -0.877429 | 6.57174e-175 | 3.94304e-174 | True |
| tree_depth | Parsimony Pressure GP | Standard GP | 1770 | -1.12825 | 777 | 854 | 139 | -0.826135 | 3.24145e-105 | 9.72435e-105 | True |
| tree_depth | Parsimony Pressure GP | gplearn | 1770 | -4.64689 | 1082 | 460 | 228 | -0.840726 | 2.1637e-153 | 1.08185e-152 | True |
| tree_depth | Standard GP | gplearn | 1770 | -3.51864 | 969 | 389 | 412 | -0.62069 | 4.8642e-89 | 9.7284e-89 | True |
| runtime_seconds | Full VRC-GP | Parsimony Pressure GP | 1770 | -0.214929 | 835 | 0 | 935 | -0.054876 | 0.0455348 | 0.0455348 | True |
| runtime_seconds | Full VRC-GP | Standard GP | 1770 | -1.40405 | 1266 | 0 | 504 | -0.655586 | 3.93146e-126 | 7.86291e-126 | True |
| runtime_seconds | Full VRC-GP | gplearn | 1770 | 1.9958 | 0 | 0 | 1770 | 1 | 9.90069e-291 | 5.94041e-290 | True |
| runtime_seconds | Parsimony Pressure GP | Standard GP | 1770 | -1.18912 | 1376 | 0 | 394 | -0.715342 | 8.61374e-150 | 2.58412e-149 | True |
| runtime_seconds | Parsimony Pressure GP | gplearn | 1770 | 2.21073 | 0 | 0 | 1770 | 1 | 9.90069e-291 | 5.94041e-290 | True |
| runtime_seconds | Standard GP | gplearn | 1770 | 3.39985 | 0 | 0 | 1770 | 1 | 9.90069e-291 | 5.94041e-290 | True |

## 5. Per-Generation Runtime vs. Theoretical Big-O

- Generation rows analyzed: **172,841**
- Unique training sample sizes (`N`): `[500, 7000]`
- Tree size range (`S`): `1 .. 43`
- Binned `O(N·S)` OLS fit: `mean_T = 0.06483 + 1.379e-06 * (N * S)` (**R² = 0.7681**)
- Empirical log-log fit (`log(T) = a + alpha*log(N) + beta*log(S)`): `alpha_N = 0.2031268468893504`, `beta_S = 0.516197417989775`, `R² = 0.3261300035887036`

| scope | model | n_observations | n_unique_N | n_unique_S | intercept | coef_NS | coef_S | alpha_N | beta_S | r2 | rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_methods | T = c0 + c1*(N*S) | 172841 | 2 | 40 | 0.0409649 | 1.47088e-06 | N/A | N/A | N/A | 0.361951 | 0.0642114 |
| all_methods_binned | mean_T(N,S) = c0 + c1*(N*S) | 58 | 2 | 40 | 0.0648326 | 1.37893e-06 | N/A | N/A | N/A | 0.768066 | 0.071388 |
| all_methods | T = c0 + c1*(N*S) + c2*S | 172841 | 2 | 40 | 0.0402969 | 1.0135e-06 | 0.0032679 | N/A | N/A | 0.363387 | 0.0641391 |
| all_methods_loglog | log(T) = a + alpha*log(N) + beta*log(S) | 172841 | 2 | 40 | -5.09865 | N/A | N/A | 0.203127 | 0.516197 | 0.32613 | 0.690101 |
| Full VRC-GP | T = c0 + c1*(N*S) | 45851 | 2 | 33 | 0.0441473 | 1.82217e-06 | N/A | N/A | N/A | 0.265871 | 0.0788255 |
| Parsimony Pressure GP | T = c0 + c1*(N*S) | 63342 | 2 | 35 | 0.0372817 | 1.30089e-06 | N/A | N/A | N/A | 0.418697 | 0.0392475 |
| Standard GP | T = c0 + c1*(N*S) | 63648 | 2 | 39 | 0.0415084 | 1.45057e-06 | N/A | N/A | N/A | 0.399029 | 0.0701795 |

## 6. Automated Verification Summary

- **Pairing check:** `PASS` (duplicates=0, identical_keys=True, pairwise_counts_ok=True)
- **Holm correction check:** `PASS` (family_size=6)
- **Raw-file reconciliation:** `PASS` (main_max_diff=0.00e+00, wtl_sums_ok=True, ablation_4row_ok=True)

## 7. Generated Figures

- `pareto_nmse_vs_nodes.png`
- `pareto_nrmse_vs_runtime.png`
- `pareto_ablation_nmse_vs_nodes.png`
- `big_o_scaling.png`
