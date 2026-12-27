"""gplearn baseline adapter implementing SymbolicRegressionBaseline."""

import time
import numpy as np

from .base import SymbolicRegressionBaseline
from .operator_set import GPLEARN_BUILTIN


MAX_EXPONENT_INPUT = 700.0
MAX_VALUE = 1e100


def is_gplearn_available() -> bool:
    """Return True if gplearn can be imported in the current environment."""
    try:
        # pyrefly: ignore[missing-import]
        import gplearn.genetic  # noqa: F401
        # pyrefly: ignore[missing-import]
        import gplearn.fitness  # noqa: F401
        return True
    except ImportError:
        return False


def _bounded(values):
    return np.clip(np.nan_to_num(values, nan=0.0), -MAX_VALUE, MAX_VALUE)


def _protected_exp(x):
    return np.exp(np.clip(x, -MAX_EXPONENT_INPUT, MAX_EXPONENT_INPUT))


def _protected_square(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return _bounded(np.square(x))


def _protected_pow(base, exponent):
    with np.errstate(all="ignore"):
        return _bounded(np.power(base, exponent))


def shared_function_set():
    """Return gplearn functions covering the operator set of all methods."""
    # pyrefly: ignore[missing-import]
    from gplearn.functions import make_function

    return GPLEARN_BUILTIN + (
        make_function(function=_protected_exp, name="exp", arity=1, wrap=False),
        make_function(
            function=_protected_square, name="square", arity=1, wrap=False
        ),
        make_function(function=_protected_pow, name="pow", arity=2, wrap=False),
    )


class GPLearnBaseline(SymbolicRegressionBaseline):
    """Adapter for gplearn.genetic.SymbolicRegressor with exact evaluation counting.

    Note:
        gplearn is optional. If it is not installed in the active environment,
        calling fit() raises ImportError with installation instructions.
    """

    def __init__(
        self,
        population_size=40,
        generations=20,
        tournament_size=3,
        parsimony_coefficient=0.001,
        random_seed=42,
        max_evaluations=None,
    ):
        super().__init__()

        if max_evaluations is not None:
            if not isinstance(max_evaluations, (int, np.integer)) or max_evaluations < 1:
                raise ValueError("max_evaluations must be a positive integer or None.")
            max_evaluations = int(max_evaluations)

        self.population_size = population_size
        self.generations = generations
        self.tournament_size = tournament_size
        self.parsimony_coefficient = parsimony_coefficient
        self.random_seed = random_seed
        self.max_evaluations = max_evaluations

        self.best_rmse = None
        self.function_evaluations = 0
        self.gradient_evaluations = 0
        self.total_evaluations = 0
        self.budget_exhausted = False
        self.depth = None
        self.generation_log = []

    def fit(self, X, y):
        try:
            # pyrefly: ignore[missing-import]
            from gplearn.fitness import make_fitness
            # pyrefly: ignore[missing-import]
            from gplearn.genetic import SymbolicRegressor
        except ImportError as exc:
            raise ImportError(
                "gplearn is not installed in this Python environment. "
                "Install it (for example: `pip install gplearn`) to run GPLearnBaseline."
            ) from exc

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2 or X.shape[0] != len(y):
            raise ValueError("X and y must have compatible shapes.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain finite values.")

        self.function_evaluations = 0
        self.gradient_evaluations = 0
        self.total_evaluations = 0
        self.budget_exhausted = False
        self.depth = None
        self.generation_log = []

        # Compute a conservative generation count so gplearn usually finishes
        # cleanly within the budget without relying on mid-generation aborts.
        if self.max_evaluations is not None:
            effective_generations = max(
                1,
                min(self.generations, self.max_evaluations // self.population_size),
            )
            effective_population = min(self.population_size, self.max_evaluations)
        else:
            effective_generations = self.generations
            effective_population = self.population_size

        def counted_rmse(y_true, y_pred, sample_weight):
            if (
                self.max_evaluations is not None
                and self.total_evaluations >= self.max_evaluations
            ):
                self.budget_exhausted = True
                # Return penalty rather than corrupting gplearn's internal state.
                return 1e12

            self.function_evaluations += 1
            self.total_evaluations = self.function_evaluations

            y_true = np.asarray(y_true, dtype=float)
            y_pred = np.asarray(y_pred, dtype=float)
            if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
                return 1e12

            w = np.asarray(sample_weight, dtype=float)
            denom = float(np.sum(w))
            if denom <= 0 or not np.isfinite(denom):
                return 1e12

            diff = y_pred - y_true
            mse = float(np.sum(w * diff * diff) / denom)
            if not np.isfinite(mse):
                return 1e12

            return float(np.sqrt(mse))

        metric = make_fitness(
            function=counted_rmse,
            greater_is_better=False,
            wrap=False,
        )

        self.model = SymbolicRegressor(
            population_size=effective_population,
            generations=effective_generations,
            tournament_size=min(self.tournament_size, effective_population),
            parsimony_coefficient=self.parsimony_coefficient,
            function_set=shared_function_set(),
            metric=metric,
            random_state=self.random_seed,
            n_jobs=1,
        )

        start_time = time.perf_counter()
        self.model.fit(X, y)
        self.runtime = time.perf_counter() - start_time

        program = getattr(self.model, "_program", None)
        self.expression = str(program) if program is not None else ""
        self.complexity = (
            int(getattr(program, "length_", 0)) if program is not None else None
        )
        self.depth = (
            int(getattr(program, "depth_", 0)) if program is not None else None
        )

        preds = self.predict(X)
        self.best_rmse = float(np.sqrt(np.mean((preds - y) ** 2)))

        if (
            self.max_evaluations is not None
            and self.total_evaluations >= self.max_evaluations
        ):
            self.budget_exhausted = True

        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")

        X = np.asarray(X, dtype=float)
        preds = np.asarray(self.model.predict(X), dtype=float).reshape(-1)
        if not np.all(np.isfinite(preds)):
            raise ValueError(
                "The discovered gplearn expression produced non-finite predictions."
            )
        return preds

    def get_expression(self):
        return self.expression

    def get_complexity(self):
        return self.complexity

    def get_evaluation_count(self):
        return self.total_evaluations

    def get_result(self):
        """Return a consistent summary dictionary for the common runner."""
        return {
            "method": "gplearn",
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
            "n_generations_logged": len(self.generation_log),
            "status": "success" if self.model is not None else "not_fitted",
            "error": "",
        }
