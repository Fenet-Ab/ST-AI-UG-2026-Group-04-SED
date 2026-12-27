# Shared Baseline Evaluation Budget Rule

Every baseline evaluated through `src/vrc_gp/baselines/runner.py` obeys the same budget and data-split rules.

## 1. Definition of One Evaluation

```text
total_evaluations = function_evaluations + gradient_evaluations
```

- **Function evaluation (`function_evaluations`):** one full pass evaluating a candidate expression on the training subset `(X_train, y_train)` to compute fitness or loss.
- **Gradient evaluation (`gradient_evaluations`):** one finite-difference perturbed pass evaluating a candidate expression on `(X_train, y_train)` inside constant optimization (Levenberg-Marquardt, or L-BFGS-B in one ablation).
- Methods without constant fitting (`Standard GP`, `Parsimony Pressure GP`, `gplearn`) have `gradient_evaluations = 0`.
- **Repeated expressions:** the in-house GP methods store the error of every expression they evaluate. An expression that appears again reuses it without a data pass, so it is not counted.

## 2. Hard Cap, Utilization & Early Stopping

- Every method receives the **exact same** `max_evaluations` integer budget (`B`).
- **Hard budget compliance (`within_budget`):** `total_evaluations <= B`. Any run exceeding `B` is recorded honestly with `within_budget = False`.
- **Budget utilization:** when a method has **not** stopped early on an exact solution, `total_evaluations` should land within **±5%** of `B` (`[0.95 * B, 1.05 * B]`, targeting `[0.95 * B, B]`).
- **External stopping granularity:** PySR and Operon check the budget only between steps, so their adapters stop slightly early. PySR is given `0.95 * B` (`PYSR_BUDGET_MARGIN = 0.05`) and Operon `B - 10` (`OPERON_BUDGET_MARGIN = 10`). The tuned PySR settings run longer steps: in 40 tuning runs at `B = 10,000`, PySR without units used between 96% and 109% of `B` (mean 99.7%), and at `B = 100,000` between 95% and 102%. In the reported runs the largest excess was 16%. Runs above `B` are kept and recorded with `within_budget = False`; the excess can only favour PySR.
- **Legitimate early stopping:** if a method discovers an exact zero-error training solution (e.g., `gplearn` stopping at `RMSE == 0.0` on `I.12.1` after 121–201 evaluations), stopping early is valid and must **not** be treated as under-utilization or forced to waste extra evaluations.

## 3. Data-Split Isolation

- `fit(X_train, y_train)` receives **only** a copy of the training subset (identical across every method for a given `(dataset, seed)`).
- Validation and test splits are used strictly after `fit()` finishes for `predict()` and metric reporting (`RMSE`, `NRMSE`, `MAE`, `R²`).

## 4. Per-Method Enforcement

| Method | Adapter | Budget Mechanism | Exact Counter? |
|---|---|---|---|
| Standard GP | `StandardGPBaseline` | `genetic_programming(..., max_evaluations=B)` | Yes (`function_evaluations + 0`) |
| Parsimony Pressure GP | `ParsimonyPressureGPBaseline` | `genetic_programming(..., max_evaluations=B)` | Yes (`function_evaluations + 0`) |
| Full VRC-GP | `FullVRCGPBaseline` | `genetic_programming(..., constant_optimization_method="levenberg-marquardt", unique_population=True, max_evaluations=B)` | Yes (`function_evaluations + gradient_evaluations`) |
| gplearn | `GPLearnBaseline` | `effective_generations = max(1, B // population_size)` + wrapped `make_fitness` callback counter | Yes (`function_evaluations + 0`) |
| Operon | `OperonBaseline` | `max_evaluations=B - 10`, settings confirmed by `scripts/tune_operon.py` (32 settings), Levenberg-Marquardt constant fitting | Yes (residual evaluations are function evaluations, Jacobian evaluations are gradient evaluations) |
| PySR, PySR (units) | `PySRBaseline` | settings from `scripts/tune_pysr.py` (`PYSR_SETTINGS` and `PYSR_UNITS_SETTINGS` in `configs/benchmark_methods.py`), cycles scaled to about 20 iterations over the budget, `max_evals=0.95 * B` | Yes, via a `SymbolicRegression.on_search_end!` plugin (`sum(sum, search_state.num_evals)`) |
| uDSR | `UDSRBaseline` (container) | sampling stops one batch before `B` | Sampled expressions only: the least-squares fits of its polynomial term are not counted, which favours uDSR |
| AI Feynman | `AIFeynmanBaseline` (container) | wall-clock limit; it has no evaluation limit | No: compare it by time only |

## 5. Unified Output Schema

All methods return the same columns, `RESULT_FIELDS` (`src/vrc_gp/baselines/runner.py`):

`method`, `status`, `expression`, `complexity`, `node_count`, `tree_depth`, `runtime_seconds`, `train_rmse`, `train_nrmse`, `validation_rmse`, `validation_nrmse`, `test_rmse`, `test_nrmse`, `test_mae`, `test_r2`, `extrapolation_nrmse`, `extrapolation_r2`, `recovered`, `unit_consistent`, `matches_target_unit`, `function_evaluations`, `gradient_evaluations`, `total_evaluations`, `evaluation_budget`, `within_budget`, `budget_exhausted`, `invalid_rate_before_pct`, `invalid_rate_after_pct`, `mean_generation_time_seconds`, `n_generations_logged`, `peak_rss_memory_mb`, `error`.
