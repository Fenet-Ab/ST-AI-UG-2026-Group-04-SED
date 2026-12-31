"""Adapters for the project's custom GP variants using the shared baseline interface."""

import time
import numpy as np

from .base import SymbolicRegressionBaseline
from ..gp.algorithm import genetic_programming
from ..expression.evaluator import evaluate


class CustomGPBaseline(SymbolicRegressionBaseline):
    """Adapter for the project's genetic programming algorithm.

    Tracks exact function, gradient, and total evaluations and exposes a
    consistent result dictionary via get_result().
    """

    def __init__(
        self,
        method="standard",
        population_size=40,
        generations=20,
        max_depth=3,
        crossover_rate=0.8,
        mutation_rate=0.2,
        tournament_size=3,
        random_seed=42,
        max_evaluations=None,
        use_repair=None,
        use_complexity=None,
        complexity_metric=None,
        complexity_weight=None,
        variant=None,
        constant_optimization_method="nelder-mead",
        constant_optimization_rate=0.0,
        constant_optimization_iterations=15,
        variable_dimensions=None,
        target_dimension=None,
        reject_invalid=False,
        unique_population=False,
    ):
        super().__init__()

        if method not in ("standard", "parsimony", "full"):
            raise ValueError(
                "method must be 'standard', 'parsimony', or 'full'."
            )

        self.method = method
        self.population_size = population_size
        self.generations = generations
        self.max_depth = max_depth
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.random_seed = random_seed
        self.max_evaluations = max_evaluations
        self.use_repair = use_repair
        self.use_complexity = use_complexity
        self.complexity_metric = complexity_metric
        self.complexity_weight = complexity_weight
        self.variant = variant
        self.constant_optimization_method = constant_optimization_method
        self.constant_optimization_rate = constant_optimization_rate
        self.constant_optimization_iterations = constant_optimization_iterations
        self.variable_dimensions = variable_dimensions
        self.target_dimension = target_dimension
        self.reject_invalid = reject_invalid
        self.unique_population = unique_population

        self.best_rmse = None
        self.history = None
        self.diagnostics = None
        self.function_evaluations = 0
        self.gradient_evaluations = 0
        self.total_evaluations = 0
        self.budget_exhausted = False
        self.depth = None
        self.invalid_rate_before_pct = None
        self.invalid_rate_after_pct = None
        self.repair_success_rate = None
        self.mean_generation_time_seconds = None
        self.generation_log = []

    def _resolve_gp_kwargs(self):
        if self.method == "standard":
            default_repair = False
            default_weight = 0.0
            default_metric = "linear"
            default_use_complexity = None
            default_variant = None
        elif self.method == "parsimony":
            default_repair = False
            default_weight = 0.01
            default_metric = "linear"
            default_use_complexity = None
            default_variant = None
        else:
            default_repair = True
            default_weight = 0.01
            default_metric = "mdl_bic"
            default_use_complexity = True
            default_variant = "full"

        return {
            "use_repair": default_repair if self.use_repair is None else self.use_repair,
            "complexity_weight": (
                default_weight if self.complexity_weight is None else self.complexity_weight
            ),
            "complexity_metric": (
                default_metric if self.complexity_metric is None else self.complexity_metric
            ),
            "use_complexity": (
                default_use_complexity if self.use_complexity is None else self.use_complexity
            ),
            "variant": default_variant if self.variant is None else self.variant,
        }

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        resolved = self._resolve_gp_kwargs()

        start_time = time.perf_counter()

        (
            self.model,
            self.best_rmse,
            self.history,
            self.diagnostics,
        ) = genetic_programming(
            X,
            y,
            population_size=self.population_size,
            generations=self.generations,
            max_depth=self.max_depth,
            use_repair=resolved["use_repair"],
            crossover_rate=self.crossover_rate,
            mutation_rate=self.mutation_rate,
            tournament_size=self.tournament_size,
            random_seed=self.random_seed,
            complexity_weight=resolved["complexity_weight"],
            constant_optimization_rate=self.constant_optimization_rate,
            constant_optimization_iterations=self.constant_optimization_iterations,
            constant_optimization_method=self.constant_optimization_method,
            max_evaluations=self.max_evaluations,
            variable_dimensions=self.variable_dimensions,
            target_dimension=self.target_dimension,
            reject_invalid=self.reject_invalid,
            unique_population=self.unique_population,
            variant=resolved["variant"],
            use_complexity=resolved["use_complexity"],
            complexity_metric=resolved["complexity_metric"],
            return_diagnostics=True,
        )

        self.runtime = time.perf_counter() - start_time

        self.expression = self.model.to_string()
        self.complexity = self.model.size()
        self.depth = self.model.depth()
        self.function_evaluations = int(self.diagnostics["function_evaluations"])
        self.gradient_evaluations = int(self.diagnostics["gradient_evaluations"])
        self.total_evaluations = int(self.diagnostics["total_evaluations"])
        self.budget_exhausted = bool(self.diagnostics["budget_exhausted"])
        self.invalid_rate_before_pct = float(
            self.diagnostics["invalid_rate_before_pct"]
        )
        self.invalid_rate_after_pct = float(
            self.diagnostics["invalid_rate_after_pct"]
        )
        self.repair_success_rate = self.diagnostics["repair_success_rate"]
        self.mean_generation_time_seconds = float(
            self.diagnostics.get("mean_generation_time_seconds", 0.0)
        )
        self.generation_log = list(self.diagnostics.get("generation_log", []))

        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")

        X = np.asarray(X, dtype=float)
        predictions = evaluate(self.model, X)

        if not np.all(np.isfinite(predictions)):
            raise ValueError(
                "The discovered expression produced non-finite predictions."
            )

        return predictions

    def get_expression(self):
        return self.expression

    def get_complexity(self):
        return self.complexity

    def get_depth(self):
        return self.depth

    def get_evaluation_count(self):
        return self.total_evaluations

    def get_generation_log(self):
        return self.generation_log

    def get_result(self):
        """Return a consistent summary dictionary for the common runner."""
        return {
            "method": self.method,
            "expression": self.expression,
            "complexity": self.complexity,
            "depth": self.depth,
            "runtime_seconds": self.runtime,
            "mean_generation_time_seconds": self.mean_generation_time_seconds,
            "train_rmse": self.best_rmse,
            "function_evaluations": self.function_evaluations,
            "gradient_evaluations": self.gradient_evaluations,
            "total_evaluations": self.total_evaluations,
            "evaluation_budget": self.max_evaluations,
            "budget_exhausted": self.budget_exhausted,
            "invalid_rate_before_pct": self.invalid_rate_before_pct,
            "invalid_rate_after_pct": self.invalid_rate_after_pct,
            "repair_success_rate": self.repair_success_rate,
            "n_generations_logged": len(self.generation_log),
            "status": "success" if self.model is not None else "not_fitted",
            "error": "",
        }


class StandardGPBaseline(CustomGPBaseline):
    """Standard GP without repair or complexity penalty."""

    def __init__(self, **kwargs):
        super().__init__(method="standard", **kwargs)


class ParsimonyPressureGPBaseline(CustomGPBaseline):
    """GP with a linear expression-size penalty."""

    def __init__(self, **kwargs):
        super().__init__(method="parsimony", **kwargs)


class FullVRCGPBaseline(CustomGPBaseline):
    """Repair, MDL/BIC objective, constant fitting, no copies of expressions."""

    def __init__(
        self,
        constant_optimization_method="levenberg-marquardt",
        constant_optimization_rate=0.05,
        constant_optimization_iterations=5,
        unique_population=True,
        **kwargs,
    ):
        super().__init__(
            method="full",
            constant_optimization_method=constant_optimization_method,
            constant_optimization_rate=constant_optimization_rate,
            constant_optimization_iterations=constant_optimization_iterations,
            unique_population=unique_population,
            **kwargs,
        )
