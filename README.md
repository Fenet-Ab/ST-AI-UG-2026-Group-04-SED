# VRC-GP: Validity-Repair and Complexity-Aware Genetic Programming

A from-scratch Python framework for **Symbolic Equation Discovery (SED)** that unifies **derivative-free tree search**, **MDL/BIC complexity control**, **7D SI dimensional & numerical validity repair**, and **budgeted L-BFGS-B constant optimization** inside one reproducible benchmark pipeline.

> **Course Project:** Addis Ababa University — College of Technology and Built Environment, School of Information Technology and Engineering, Department of Software Engineering (AI Stream)  
> **Course:** Selected Topics in AI (`SECT-5311`) · **Group 04** · Submitted to **Dr. Beakal Gizachew**

| Member | ID | Role |
|---|---|---|
| Betsinat Amare | `UGR/8102/15` | Literature search, AST/units/validation core |
| Fenet Abilu | `UGR/5813/15` | PRISMA 2020 review, incremental runner, Step 9 analysis |
| Sumeya Ibrahim | `UGR/6702/15` | P1–P5 framework, repair pass, data loader & Nguyen pipeline |
| Dawit Mekonnen | `UGR/3391/13` | Selection/operators, shared baselines & Stage 5 statistics |
| Habtewold Degfie | `UGR/9739/15` | MDL/BIC fitness, L-BFGS-B optimizer, GP loop & ablations |
| Biruk Seyoum | `UGR/8267/15` | References, Feynman data pipeline & benchmark runners |

---

## Table of Contents

- [Project Overview & Desirable Properties (P1–P5)](#project-overview--desirable-properties-p1p5)
- [How VRC-GP Works](#how-vrc-gp-works)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Quick Verification (Tests & Audits)](#quick-verification-tests--audits)
- [Running Experiments & Getting Results](#running-experiments--getting-results)
- [Key Experimental Results](#key-experimental-results)
- [Generated Figures](#generated-figures)
- [Reproducibility & Hardware](#reproducibility--hardware)
- [Honest Limitations](#honest-limitations)

---

## Project Overview & Desirable Properties (P1–P5)

Our PRISMA 2020 systematic review (1,204 Scopus records → 489 screened → 181 included → 16 analysed across 6 paradigms) found that **none** of the reviewed 2023–2026 studies satisfied all five desirable properties simultaneously—and **0 of 16** demonstrated explicit validity repair (**P3**).

VRC-GP implements and experimentally verifies all five properties from scratch:

| Code | Property | Status | Implementation |
|---|---|---|---|
| **P1** | Derivative-Free Tree Search | ✓ | Custom GP over AST trees (`tournament=3`, `crossover=0.8`, structural `mutation=0.2`, elitism). |
| **P2** | Complexity-Aware Objective | ✓ | Exact MDL/BIC score combining training MSE, node count `|T|`, and feature count `m`. |
| **P3** | Constraint & Validity Repair | ✓ | Bottom-up repair fixing 7D SI unit mismatches, domain errors (`/`, `^`, `ln`, `sqrt`, `exp`), and depth. |
| **P4** | Numerical Constant Optimization | ✓ | Budgeted `L-BFGS-B` on dimensionless leaf constants (training split only, FD gradients). |
| **P5** | From-Scratch Implementation | ✓ | Entire search engine written in custom Python (`numpy`/`scipy` only). `gplearn` & `PySR` are external baselines only. |

---

## How VRC-GP Works

```text
Training split (X_train, y_train_noisy) + 7D SI variable dimensions D
  │
  ▼
1. Initialize population (P = 30, max_depth = 5)
   • Binary ops: +, -, *, /, ^    |  Unary ops: square, sin, cos, ln, sqrt, exp
   • Terminals:  Variables (65%), dimensionless ConstantNode ~ U(-5,5) (25%), PiNode (10%)
   • Depth-guarded structured seeds (squared-variable & variable-product templates)
  │
  ▼
2. Generation Loop (up to G = 50 generations; stops strictly at total_evaluations = 1,000)
   ├─► Safe evaluation + cached RMSE  (guards /, ln, sqrt, exp + _sanitize -> 0 NaN/Inf)
   ├─► MDL/BIC fitness scoring & 1-elite preservation:
   │       L(T) = (n / 2) * ln(MSE + 1e-12) + ((|T| + m) / 2) * ln(n)
   ├─► Tournament selection (size = 3)
   ├─► Subtree crossover (p = 0.8) & structural-only mutation (p = 0.2; NO constant jitter)
   ├─► Bottom-up dimensional & domain repair (reuses valid subtrees before fallback constants)
   └─► With p = 0.05: L-BFGS-B constant optimization (≤ 5 iters, training split only,
       both function and finite-difference gradient evaluations charged to budget)
       + post-optimization repair
  │
  ▼
3. Output best valid tree T* → evaluated once on clean validation & test splits
```

### Shared Evaluation Budget Rule
Documented in [`src/vrc_gp/baselines/BUDGET_RULE.md`](src/vrc_gp/baselines/BUDGET_RULE.md):
- `total_evaluations = function_evaluations + gradient_evaluations <= 1,000`
- All 5 methods (`Standard GP`, `Parsimony Pressure GP`, `Full VRC-GP`, `gplearn`, `PySR`) share the exact same splits, noise levels, seeds, and **28-field `RESULT_FIELDS` output schema** (`src/vrc_gp/baselines/runner.py`).
- `PySR` uses the official `SymbolicRegression.on_search_end!` plugin to record exact `search_state.num_evals` with `PYSR_BUDGET_MARGIN = 50`.

---

## Repository Structure

```text
symbolic-equation-discovery/
├── configs/
│   └── ablation_config.py               # Stage 4 & Step 5 ablation presets
├── data/
│   ├── evaluation/{feynman,nguyen}/     # ground_truth.json & 7D SI dimension maps (100 + 12)
│   └── splits/{feynman,nguyen}/         # Deterministic 70/15/15 splits (7000 / 1500 / 1500)
├── src/vrc_gp/
│   ├── data_loader.py                   # Shared load_problem(name, sigma, seed, benchmark)
│   ├── expression/                      # nodes, tree, units, validation, repair, evaluator
│   ├── gp/                              # initialization, selection, operators, fitness,
│   │                                    # constant_optimization (L-BFGS-B), algorithm
│   └── baselines/                       # base, custom_gp, gplearn_baseline, pysr_baseline,
│                                        # runner, resource_monitor, BUDGET_RULE.md
├── scripts/
│   ├── import_full_feynman.py           # Generate 100 Feynman datasets via SRToolkit
│   ├── generate_nguyen_data.py          # Generate 12 Nguyen datasets locally
│   ├── create_{full_feynman,nguyen}_splits.py
│   ├── audit_ground_truth_dimensions.py # 112/112 unit check
│   ├── validate_{ground_truth,nguyen_ground_truth}.py
│   ├── verify_repair_10000.py           # 10,000 random crossover/mutation stress test
│   ├── select_vrc_gp_config.py          # Validation-only hyperparameter sweep
│   ├── run_full_baseline_benchmark.py   # Resumable persistent-worker benchmark runner
│   ├── run_four_way_ablation.py         # 4-way Stage 4 ablation runner
│   ├── run_lbfgs_ablation.py            # Controlled L-BFGS-B ablation + Big-O micro-benchmark
│   ├── analyze_symbolic_recovery.py     # SymPy + numerical equivalence checker
│   ├── analyze_stage5_statistics.py     # Stage 4/5 Wilcoxon + Holm analysis
│   └── analyze_step9.py                 # All-method Wilcoxon + Holm, W/T/L, Pareto & Big-O
├── tests/                               # 70 unit tests across 7 modules
└── results/                             # Saved CSVs, JSON summaries, Markdown reports & PNGs
```

---

## Environment Setup

The project uses two virtual environments on the experiment machine (`Ubuntu 24.04.5 LTS`, Python `3.12.3`):

- **`.venv`** — main benchmark & test environment (includes `gplearn 0.4.3`, `pysr 2.7.3`, `juliacall 0.9.36` / Julia `1.11`, `scikit-learn 1.10.0`, `psutil 7.2.2`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `pandas 3.1.2`).
- **`venv`** — plotting & Step 9 analysis environment (includes **`matplotlib 3.11.2`** plus `numpy`, `scipy`, `sympy`, `pandas`).

> **Tip (ROS 2 `PYTHONPATH` clash):** If your shell sources ROS 2, prefix commands with `env -u PYTHONPATH` so pytest does not attempt to load ROS plugins.

```bash
# Install dependencies into a fresh environment (example)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Verification (Tests & Audits)

```bash
# 1. Run all 70 unit tests
env -u PYTHONPATH ./.venv/bin/python -m pytest \
  tests/test_core.py tests/test_units.py tests/test_data_loader.py \
  tests/test_constant_optimization.py tests/test_mdl_bic.py \
  tests/test_ablation_switches.py tests/test_baselines.py -v

# 2. Verify all 112 ground-truth formulas numerically and dimensionally
env -u PYTHONPATH ./.venv/bin/python scripts/validate_ground_truth.py
env -u PYTHONPATH ./.venv/bin/python scripts/validate_nguyen_ground_truth.py
env -u PYTHONPATH ./.venv/bin/python scripts/audit_ground_truth_dimensions.py

# 3. Stress-test validity repair on 10,000 random crossover/mutation trees
env -u PYTHONPATH ./.venv/bin/python scripts/verify_repair_10000.py
```

---

## Running Experiments & Getting Results

### 1. Run the Complete 5-Method Nguyen Benchmark (`5,400` runs)
```bash
env -u PYTHONPATH ./.venv/bin/python scripts/run_full_baseline_benchmark.py \
  --benchmarks nguyen \
  --seeds $(seq 0 29) \
  --sigmas 0 0.01 0.05 \
  --subset-size 1000000 \
  --budget 1000 \
  --max-workers 1 \
  --worker-max-tasks 200 \
  --pysr-worker-max-tasks 100 \
  --checkpoint-interval 50 \
  --timeout-seconds 1800 \
  --output-dir results/submission_nguyen
```

### 2. Run / Resume the Full 112-Equation Benchmark (`50,400` runs)
The runner flushes rows incrementally and supports safe crash/`Ctrl+C` resume—just re-run the **exact same command** (do **not** add `--no-resume`):
```bash
env -u PYTHONPATH ./.venv/bin/python scripts/run_full_baseline_benchmark.py \
  --benchmarks feynman nguyen \
  --seeds $(seq 0 29) \
  --sigmas 0 0.01 0.05 \
  --subset-size 1000000 \
  --budget 1000 \
  --max-workers 1 \
  --worker-max-tasks 200 \
  --pysr-worker-max-tasks 100 \
  --checkpoint-interval 50 \
  --timeout-seconds 1800 \
  --output-dir results/full_baseline_benchmark_exact112
```

### 3. Run the Controlled L-BFGS-B Ablation & Isolated Big-O Micro-Benchmark
```bash
env -u PYTHONPATH ./venv/bin/python scripts/run_lbfgs_ablation.py \
  --subset-size 1000000 \
  --seeds $(seq 0 14) \
  --workers 2 \
  --output-dir results/lbfgs_ablation_full
```

### 4. Generate Step 9 Statistical Analysis, Tables & Plots
Uses `./venv/bin/python` (for `matplotlib`):
```bash
# Optional: compute exact SymPy + numerical symbolic recovery first
env -u PYTHONPATH ./venv/bin/python scripts/analyze_symbolic_recovery.py \
  --input results/submission_nguyen/baseline_results.csv \
  --output results/submission_nguyen/symbolic_recovery.csv

# Run paired Wilcoxon + Holm, W/T/L tables, 4-row ablation, Pareto & Big-O plots
env -u PYTHONPATH ./venv/bin/python scripts/analyze_step9.py \
  --results results/submission_nguyen/baseline_results.csv \
  --ablation results/four_way_ablation_stage4.csv \
  --ablation-recovery results/symbolic_recovery_stage4.csv \
  --generation-csv results/submission_nguyen/generation_metrics.csv \
  --output-dir results/step9_analysis_nguyen
```

Every Step 9 output directory produces: `main_table.csv`, `pairwise_wilcoxon_holm.csv`, `win_tie_loss_long.csv`, `win_tie_loss_matrix_*.csv`, `ablation_table_4row.csv`, `big_o_fit.{csv,json}`, `pareto_*.png`, `big_o_scaling.png`, `STEP9_VERIFICATION.json`, and `STEP9_ANALYSIS_REPORT.md`.

---

## Key Experimental Results

### A. Complete 5-Method Nguyen Benchmark (`5,400` runs · `1,080` paired blocks/method · `0` failures)
Source: [`results/step9_analysis_nguyen/STEP9_ANALYSIS_REPORT.md`](results/step9_analysis_nguyen/STEP9_ANALYSIS_REPORT.md)

| Method | Test NMSE (mean ± SD) | Test NRMSE (mean ± SD) | Nodes | Depth | Inv. Before → After | Runtime (s) | Mean Evals (`InB`) | Mean / Max RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full VRC-GP** | **`0.1910 ± 0.2440`** | `0.3491 ± 0.2630` | `8.19 ± 5.94` | `3.17 ± 1.74` | **`8.62% → 0.00%`** | `3.562 ± 1.451` | `1000.0` (`100%`) | `101.7 / 119.3 MB` |
| Standard GP | `0.1978 ± 0.4436` | **`0.3353 ± 0.2923`** | `9.26 ± 6.01` | `3.70 ± 1.64` | `29.76% → 29.76%` | `4.877 ± 2.691` | `1000.0` (`100%`) | `111.9 / 118.6 MB` |
| Parsimony GP | `0.2185 ± 0.2852` | `0.3782 ± 0.2748` | **`6.15 ± 4.14`** | **`2.78 ± 1.68`** | `23.08% → 23.08%` | `3.491 ± 1.672` | `1000.0` (`100%`) | `105.3 / 118.6 MB` |
| gplearn | `0.3045 ± 0.4013` | `0.4375 ± 0.3365` | `21.84 ± 27.83` | `5.33 ± 4.95` | N/A | `0.454 ± 0.083` | `1000.0` (`100%`) | `114.9 / 120.7 MB` |
| PySR *(budget-matched)* | `0.2106 ± 0.2407` | `0.3839 ± 0.2516` | `7.04 ± 4.92` | N/A | N/A | **`0.355 ± 2.328`** | `955.1` (`100%`) | `951.5 / 1024.9 MB` |

- **Highlights:** `Full VRC-GP` achieved the **lowest mean Test NMSE** and significantly outperformed **`Parsimony GP`** (`p_holm = 2.47e-4`), **`gplearn`** (`p_holm = 1.34e-10`), and budget-matched **`PySR`** (`p_holm = 1.65e-3`) while using **~8.6× less RAM** than `PySR` and maintaining **`0.00%`** invalid expressions. *(Note: `PySR`'s runtime SD reflects 11 cold Julia boots; median warm runtime is `0.110 s`.)*

### B. Partial Feynman Benchmark (`7,131` runs · `20/100` eqs · `1,770` paired blocks · 4 Python methods; `PySR` not yet run)
Source: [`results/step9_analysis_exact112_partial/STEP9_ANALYSIS_REPORT.md`](results/step9_analysis_exact112_partial/STEP9_ANALYSIS_REPORT.md)

| Method | Test NMSE (mean ± SD) | Test NRMSE (mean ± SD) | Nodes | Depth | Inv. Before → After | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| **Full VRC-GP** | `0.4891 ± 0.4216` | `0.5772 ± 0.3950` | `4.46 ± 4.52` | **`1.59 ± 1.69`** | **`14.46% → 0.00%`** | `2.474 ± 0.965` |
| Parsimony GP | `0.4484 ± 0.4251` | `0.5457 ± 0.3883` | **`4.37 ± 3.50`** | `1.79 ± 1.60` | `33.67% → 33.67%` | `2.689 ± 1.344` |
| Standard GP | **`0.3738 ± 0.3773`** | **`0.4924 ± 0.3625`** | `7.56 ± 5.60` | `2.92 ± 1.93` | `46.58% → 46.58%` | `3.878 ± 2.264` |
| gplearn | `0.3939 ± 0.4284` | `0.5204 ± 0.3510` | `34.52 ± 47.77` | `6.44 ± 6.92` | N/A | **`0.478 ± 0.140`** |

- **Highlights:** Clear **validity/parsimony vs. accuracy trade-off** under a tight `1,000`-evaluation budget: `Full VRC-GP` cuts nodes by **`41%`** vs `Standard GP` and **`87%`** vs `gplearn` (`p_holm ≤ 3.00e-87`) with **`0.00%`** invalid trees, while `Standard GP` and `gplearn` fit multi-variable Feynman targets more closely numerically using larger trees.

### C. Repair Stress Test, Ablations & Big-O Scaling
- **10,000-op repair verification** ([`results/repair_verification_10000.json`](results/repair_verification_10000.json)): `38.51%` invalid before (`3,851 / 10,000`) → **`100.0%` valid after (`0 / 10,000` invalid)**, **`0`** non-finite evaluations.
- **Stage 4 four-way ablation** ([`results/four_way_ablation_stage4.csv`](results/four_way_ablation_stage4.csv), `n = 180` paired blocks, constant opt off): `Full VRC-GP` is uniquely **Pareto-optimal** (`0.1388 ± 0.2531` NMSE, `6.39 ± 2.97` nodes); complexity control significantly reduces size and depth (`p_holm ≤ 0.00354`); exact symbolic recovery is `33.3–33.9%`.
- **Full-split L-BFGS-B ablation** ([`results/lbfgs_ablation_full/LBFGS_ABLATION_REPORT.md`](results/lbfgs_ablation_full/LBFGS_ABLATION_REPORT.md), `n = 90` paired blocks, `N = 7,000`): `r=0.05, it=5` achieves the best mean accuracy/size (`0.1514` NMSE, `0.2625` NRMSE, `6.10` nodes vs `0.1599 / 0.2756 / 6.19` off) and runs **`24.8%` faster** (`2.180 s` vs `2.898 s`, `p_holm = 1.99e-8`); accuracy difference alone is not significant at `n = 90` (`p_holm = 1.0`).
- **Big-O empirical fits:**
  - Multi-`N` per-generation time vs. $O(N \cdot S)$ (`172,841` rows): binned **`R² = 0.7681`** (`mean_T = 0.06483 + 1.379e-6 * N * S`).
  - Nguyen per-generation time vs. $O(N \cdot S)$ (`98,168` rows): binned **`R² = 0.8021`** (`mean_T = 0.05030 + 1.640e-6 * N * S`).
  - Isolated L-BFGS-B vs. $O(\text{evals} \cdot N \cdot S)$ (`80` configs): linear **`R² = 0.7602`**, log-log **`R² = 0.9910`** with **`α_evals = 0.970`** (≈ theoretical `1.0`).

---

## Generated Figures

| Figure | Description | File |
|---|---|---|
| **Figure 4.1** | Nguyen NMSE & NRMSE by noise level (95% *t*-CI) | [`results/step9_analysis_nguyen/fig_4_1_nguyen_by_noise.png`](results/step9_analysis_nguyen/fig_4_1_nguyen_by_noise.png) |
| **Figure 4.2** | Partial Feynman NMSE & NRMSE by noise level (95% *t*-CI) | [`results/step9_analysis_exact112_partial/fig_4_2_feynman_by_noise.png`](results/step9_analysis_exact112_partial/fig_4_2_feynman_by_noise.png) |
| **Figure 4.3** | Four-way ablation: NMSE vs. nodes, depth & invalid rate | [`results/stage5_statistics/fig_4_3_four_way_ablation.png`](results/stage5_statistics/fig_4_3_four_way_ablation.png) |
| **Figure 4.4** | L-BFGS-B ablation (test split) & validation-only config sweep | [`results/lbfgs_ablation_full/fig_4_4_lbfgs_ablation.png`](results/lbfgs_ablation_full/fig_4_4_lbfgs_ablation.png) |
| **Figure 4.5** | Invalid-expression rates before/after repair & violation breakdown | [`results/fig_4_5_repair_validity.png`](results/fig_4_5_repair_validity.png) |
| **Figure 4.7** | Isolated L-BFGS-B log-log scaling (`α_evals = 0.970`, `R² = 0.9910`) | [`results/lbfgs_ablation_full/fig_4_7_lbfgs_scaling.png`](results/lbfgs_ablation_full/fig_4_7_lbfgs_scaling.png) |
| **Big-O & Pareto** | Per-generation scaling & Pareto frontiers | [`results/step9_analysis_nguyen/big_o_scaling.png`](results/step9_analysis_nguyen/big_o_scaling.png), [`pareto_nmse_vs_nodes.png`](results/step9_analysis_nguyen/pareto_nmse_vs_nodes.png) |

---

## Reproducibility & Hardware

- **Hardware:** `HP Laptop 15s-eq3xxx` · `AMD Ryzen 5 5625U` (6 cores / 12 threads) · `7.1 GiB` RAM · `Ubuntu 24.04.5 LTS` · **CPU-only** (no discrete GPU).
- **Datasets:** Generated locally (`seed = 42`, `10,000` `float64` samples per equation, no normalization/standardization/clipping), split `70% / 15% / 15%` (`7,000 / 1,500 / 1,500`). Relative Gaussian noise `σ = α · std(y_train)` (`α ∈ {0, 0.01, 0.05}`) added **only to training targets** using deterministic `SeedSequence([seed, sha256(name)[:4]])`.
- **Test/Val isolation:** Hyperparameters (`r = 0.05`, `it = 5`) selected strictly on validation data (`results/validation_config_selection.json`).
- **Verification:** `70/70` unit tests passing; `112/112` ground-truth formulas verified; all Step 9 analyses pass automated pairing, Holm-family, and raw-CSV reconciliation checks (`max_diff = 0.00e+00`).

---

## Honest Limitations

1. **Partial Feynman run:** `results/full_baseline_benchmark_exact112/` currently covers the first `20 / 100` Feynman equations (`I.10.7`–`I.25.13`) across the 4 Python methods (`PySR` Phase 2 not yet run).
2. **Operator-set asymmetry:** Custom GP includes `^`, `square`, `sin`, `cos`, `ln`, `sqrt`, `exp`, `π`; budget-matched `PySR` omits `^`; `gplearn` uses only `add, sub, mul, div`.
3. **Budget-constrained accuracy trade-off:** Strong MDL/BIC pressure at `B = 1,000` shrinks Feynman trees sharply, lowering mean accuracy relative to `Standard GP` / `gplearn`. On Nguyen, `Full VRC-GP` beats `Standard GP` on mean NMSE (`0.1910` vs `0.1978`, lower variance) while `Standard GP` wins more paired ranks (`514/125/441`, `p_holm = 0.0197`).
4. **Pending symbolic recovery on full runs:** Exact SymPy recovery % is computed on Stage 4 ablation (`33.3–33.9%`) and `step8_parallel_test/`, not yet on `submission_nguyen/` or `exact112`.
5. **External SOTA scope:** `PySR` is budget-matched (not default multi-population); `PhySO`, `AI Feynman`, `Operon`, and `DSR`/`uDSR` are left for future work.
