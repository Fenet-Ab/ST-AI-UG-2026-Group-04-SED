# Controlled L-BFGS-B Ablation & Isolated Big-O Report

- **Equations (6):** `['feynman/I.12.1', 'feynman/I.14.4', 'feynman/I.24.6', 'nguyen/Nguyen-1', 'nguyen/Nguyen-5', 'nguyen/Nguyen-8']`
- **Seeds (15):** `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]` (`90` paired blocks per comparison)
- **Settings:** `sigma=0.0`, `subset_size=1000000`, `budget=1000`, `pop=30`, `gen=50`, `max_depth=5`
- **Total runtime:** `330.4s`

## 1. 3-Row L-BFGS-B Ablation Table

| Variant | Runs | Test NMSE (mean ± std) | Test NRMSE (mean ± std) | Nodes (mean ± std) | Grad Evals (mean ± std) | Inv. After (%) | Runtime s (mean ± std) |
| --- | ---: | --- | --- | --- | --- | ---: | --- |
| lbfgs_off | 90 | 0.1599 ± 0.2593 | 0.2756 ± 0.2913 | 6.19 ± 4.05 | 0.0 ± 0.0 | 0.00% | 2.898 ± 1.603 |
| lbfgs_r0.05_it5 | 90 | 0.1514 ± 0.2577 | 0.2625 ± 0.2889 | 6.10 ± 4.67 | 174.5 ± 112.0 | 0.00% | 2.180 ± 0.688 |
| lbfgs_r0.05_it15 | 90 | 0.1559 ± 0.2623 | 0.2648 ± 0.2946 | 6.57 ± 5.06 | 212.7 ± 124.1 | 0.00% | 2.171 ± 0.718 |

## 2. Paired Wilcoxon Signed-Rank + Holm Correction (family size = 3)

| Metric | Variant A | Variant B | W/T/L (A) | Mean Diff (A−B) | Effect `r` | Raw `p` | Holm `p` | Sig |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `test_nmse` | lbfgs_off | lbfgs_r0.05_it5 | 22/38/30 | +0.0084 | +0.087 | 0.5848 | 1 | False |
| `test_nmse` | lbfgs_off | lbfgs_r0.05_it15 | 22/37/31 | +0.0040 | +0.092 | 0.562 | 1 | False |
| `test_nmse` | lbfgs_r0.05_it5 | lbfgs_r0.05_it15 | 17/62/11 | -0.0045 | -0.172 | 0.438 | 1 | False |
| `test_nrmse` | lbfgs_off | lbfgs_r0.05_it5 | 22/38/30 | +0.0130 | +0.106 | 0.5062 | 1 | False |
| `test_nrmse` | lbfgs_off | lbfgs_r0.05_it15 | 22/37/31 | +0.0108 | +0.113 | 0.4761 | 1 | False |
| `test_nrmse` | lbfgs_r0.05_it5 | lbfgs_r0.05_it15 | 17/62/11 | -0.0022 | -0.143 | 0.5221 | 1 | False |
| `node_count` | lbfgs_off | lbfgs_r0.05_it5 | 22/43/25 | +0.0889 | +0.066 | 0.6905 | 0.6907 | False |
| `node_count` | lbfgs_off | lbfgs_r0.05_it15 | 26/40/24 | -0.3778 | -0.153 | 0.3454 | 0.6907 | False |
| `node_count` | lbfgs_r0.05_it5 | lbfgs_r0.05_it15 | 9/77/4 | -0.4667 | -0.527 | 0.09814 | 0.2944 | False |
| `tree_depth` | lbfgs_off | lbfgs_r0.05_it5 | 17/58/15 | +0.1222 | +0.203 | 0.3087 | 0.6173 | False |
| `tree_depth` | lbfgs_off | lbfgs_r0.05_it15 | 19/55/16 | +0.0222 | +0.030 | 0.874 | 0.874 | False |
| `tree_depth` | lbfgs_r0.05_it5 | lbfgs_r0.05_it15 | 7/80/3 | -0.1000 | -0.527 | 0.1777 | 0.5332 | False |
| `runtime_seconds` | lbfgs_off | lbfgs_r0.05_it5 | 19/0/71 | +0.7178 | +0.696 | 9.94e-09 | 1.988e-08 | True |
| `runtime_seconds` | lbfgs_off | lbfgs_r0.05_it15 | 17/0/73 | +0.7264 | +0.760 | 3.878e-10 | 1.163e-09 | True |
| `runtime_seconds` | lbfgs_r0.05_it5 | lbfgs_r0.05_it15 | 40/0/50 | +0.0086 | +0.175 | 0.1492 | 0.1492 | False |

## 3. Isolated L-BFGS-B Big-O Fit

- Configs tested: `80` (`N=[500, 1000, 2000, 4000, 7000]`, `c=[1, 2, 4, 8]`, `k=[1, 5, 10, 15]`, `3` repeats each)
- Linear OLS `T = c0 + c1*(total_evals * N * S)`: `c0=0.003883`, `c1=4.093e-09`, **R² = 0.7602**
- Log-log exponents: `alpha_N=0.203`, `alpha_evals=0.970`, `alpha_S=0.666`, **R² = 0.9910**
- Plot saved (`lbfgs_big_o.png`): `True`
