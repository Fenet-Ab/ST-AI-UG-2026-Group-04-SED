"""Operon baseline adapter implementing SymbolicRegressionBaseline."""

import time

import numpy as np

from .base import SymbolicRegressionBaseline
from .operator_set import OPERON_SYMBOLS


COEFFICIENT_DIGITS = 12

# Operon checks its budget between offspring, so it can overshoot by one local
# search (at most 10 evaluations in our tests, independent of the budget).
OPERON_BUDGET_MARGIN = 10


def is_operon_available() -> bool:
    """Return True if pyoperon can be imported in the current environment."""
    try:
        # pyrefly: ignore[missing-import]
        import pyoperon.sklearn  # noqa: F401
        return True
    except ImportError:
        return False


class OperonBaseline(SymbolicRegressionBaseline):
    """Adapter for pyoperon's SymbolicRegressor.

    Operon tunes coefficients with Levenberg-Marquardt and automatic
    differentiation. Following its own accounting, every residual evaluation
    counts as a function evaluation and every Jacobian evaluation as a
    gradient evaluation.

    search_options are passed to SymbolicRegressor unchanged; every option not
    given keeps Operon's own default.
    """

    def __init__(
        self,
        population_size=100,
        optimizer_iterations=3,
        tournament_size=5,
        max_length=50,
        max_depth=10,
        search_options=None,
        random_seed=42,
        max_evaluations=10_000,
    ):
        super().__init__()
        self.population_size = population_size
        self.optimizer_iterations = optimizer_iterations
        self.tournament_size = tournament_size
        self.max_length = max_length
        self.max_depth = max_depth
        self.search_options = dict(search_options or {})
        self.random_seed = random_seed
        self.max_evaluations = max_evaluations

        self.best_rmse = None
        self.function_evaluations = None
        self.gradient_evaluations = None
        self.total_evaluations = None
        self.budget_exhausted = None
        self.depth = None

    def fit(self, X, y):
        try:
            # pyrefly: ignore[missing-import]
            from pyoperon.sklearn import SymbolicRegressor
        except ImportError as exc:
            raise ImportError(
                "pyoperon is not installed in this Python environment. "
                "Install it (`pip install pyoperon`) to run OperonBaseline."
            ) from exc

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        population = min(self.population_size, self.max_evaluations)
        self.model = SymbolicRegressor(
            allowed_symbols=",".join(OPERON_SYMBOLS),
            population_size=population,
            pool_size=population,
            # The evaluation budget is the only stopping rule.
            generations=self.max_evaluations,
            max_evaluations=max(
                1, self.max_evaluations - OPERON_BUDGET_MARGIN
            ),
            optimizer_iterations=self.optimizer_iterations,
            tournament_size=self.tournament_size,
            max_length=self.max_length,
            max_depth=self.max_depth,
            n_threads=1,
            random_state=self.random_seed,
            **self.search_options,
        )

        start_time = time.perf_counter()
        self.model.fit(X, y)
        self.runtime = time.perf_counter() - start_time

        self.expression = self.model.get_model_string(
            self.model.model_,
            precision=COEFFICIENT_DIGITS,
            names=[f"X_{i}" for i in range(X.shape[1])],
        )
        stats = self.model.stats_
        self.complexity = int(stats["model_complexity"])
        self.function_evaluations = int(stats["residual_evaluations"])
        self.gradient_evaluations = int(stats["jacobian_evaluations"])
        self.total_evaluations = (
            self.function_evaluations + self.gradient_evaluations
        )
        self.budget_exhausted = self.total_evaluations >= self.max_evaluations
        self.best_rmse = float(np.sqrt(np.mean((self.predict(X) - y) ** 2)))
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        return np.asarray(
            self.model.predict(np.asarray(X, dtype=float)), dtype=float
        ).reshape(-1)

    def get_expression(self):
        return self.expression

    def get_complexity(self):
        return self.complexity

    def get_result(self):
        """Return the summary dictionary shared by all adapters."""
        return {
            "method": "operon",
            "expression": self.expression,
            "complexity": self.complexity,
            "depth": self.depth,
            "runtime_seconds": self.runtime,
            "mean_generation_time_seconds": None,
            "train_rmse": self.best_rmse,
            "function_evaluations": self.function_evaluations,
            "gradient_evaluations": self.gradient_evaluations,
            "total_evaluations": self.total_evaluations,
            "evaluation_budget": self.max_evaluations,
            "budget_exhausted": self.budget_exhausted,
            "invalid_rate_before_pct": None,
            "invalid_rate_after_pct": None,
            "repair_success_rate": None,
            "n_generations_logged": 0,
            "status": "success" if self.model is not None else "not_fitted",
            "error": "",
        }
