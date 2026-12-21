# Shared Baseline Evaluation Budget Rule

Every baseline evaluated through `src/vrc_gp/baselines/runner.py` obeys the same budget and data-split rules.

## 1. Definition of One Evaluation

```text
total_evaluations = function_evaluations + gradient_evaluations
```

- **Function evaluation (`function_evaluations`):** one full pass evaluating a candidate expression on the training subset `(X_train, y_train)` to compute fitness or loss.
- **Gradient evaluation (`gradient_evaluations`):** one finite-difference perturbed pass evaluating a candidate expression on `(X_train, y_train)` inside L-BFGS-B constant optimization.
- Derivative-free methods (`Standard GP`, `Parsimony Pressure GP`, `gplearn`) have `gradient_evaluations = 0`.

## 2. Hard Cap, Utilization & Early Stopping

- Every method receives the **exact same** `max_evaluations` integer budget (`B`).
- **Hard budget compliance (`within_budget`):** `total_evaluations <= B`. Any run exceeding `B` is recorded honestly with `within_budget = False`.
- **Budget utilization:** when a method has **not** stopped early on an exact solution, `total_evaluations` should land within **±5%** of `B` (`[0.95 * B, 1.05 * B]`, targeting `[0.95 * B, B]`).
- **Known external cycle-end limitation (`PySR`):** `SymbolicRegression.jl` checks `max_evals` only at the end of each cycle rather than before each individual evaluation. With `PYSR_BUDGET_MARGIN = 50` (`max_evals = max(1, B - 50)`), typical runs land in `[0.95 * B, B]`, and rare cycle-end overshoots of ~1–2% can occur (e.g., `1,016` vs. `1,000` on 1 of 30 validation-check runs, `feynman/I.12.1`, `seed=42`, recorded as `within_budget = False`).
- **Legitimate early stopping:** if a method discovers an exact zero-error training solution (e.g., `gplearn` stopping at `RMSE == 0.0` on `I.12.1` after 121–201 evaluations), stopping early is valid and must **not** be treated as under-utilization or forced to waste extra evaluations.

## 3. Data-Split Isolation

- `fit(X_train, y_train)` receives **only** a copy of the training subset (identical across every method for a given `(dataset, seed)`).
- Validation and test splits are used strictly after `fit()` finishes for `predict()` and metric reporting (`RMSE`, `NRMSE`, `MAE`, `R²`).

## 4. Per-Method Enforcement

| Method | Adapter | Budget Mechanism | Exact Counter? |
|---|---|---|---|
| Standard GP | `StandardGPBaseline` | `genetic_programming(..., max_evaluations=B)` | Yes (`function_evaluations + 0`) |
| Parsimony Pressure GP | `ParsimonyPressureGPBaseline` | `genetic_programming(..., max_evaluations=B)` | Yes (`function_evaluations + 0`) |
| Full VRC-GP | `FullVRCGPBaseline` | `genetic_programming(..., constant_optimization_method="l-bfgs-b", max_evaluations=B)` | Yes (`function_evaluations + gradient_evaluations`) |
| gplearn | `GPLearnBaseline` | `effective_generations = max(1, B // population_size)` + wrapped `make_fitness` callback counter | Yes (`function_evaluations + 0`) |
| PySR | `PySRBaseline` | `populations=1`, `population_size=6`, `tournament_selection_n=3`, `ncycles_per_iteration=1`, `optimizer_iterations=1`, `parallelism="serial"`, `deterministic=True`, `max_evals=max(1, B - 50)` | Yes via `SymbolicRegression.on_search_end!` plugin (`sum(sum, search_state.num_evals)`); 29/30 runs in `[0.95 * B, B]`, rare ~1–2% cycle-end overshoot marked `within_budget = False` |

## 5. Unified Output Schema

All methods return the exact same 28 columns in `RESULT_FIELDS` (`src/vrc_gp/baselines/runner.py`):

`method`, `status`, `expression`, `complexity`, `node_count`, `tree_depth`, `runtime_seconds`, `train_rmse`, `train_nrmse`, `validation_rmse`, `validation_nrmse`, `test_rmse`, `test_nrmse`, `test_mae`, `test_r2`, `function_evaluations`, `gradient_evaluations`, `total_evaluations`, `evaluation_budget`, `within_budget`, `budget_exhausted`, `invalid_rate_before_pct`, `invalid_rate_after_pct`, `mean_generation_time_seconds`, `n_generations_logged`, `peak_python_memory_mb`, `peak_rss_memory_mb`, `error`.
