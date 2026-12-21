"""PySR baseline adapter implementing SymbolicRegressionBaseline."""

import inspect
import tempfile
import time

import numpy as np

from .base import SymbolicRegressionBaseline

PYSR_BUDGET_MARGIN = 50
PYSR_BUDGET_POPULATION_SIZE = 6
PYSR_BUDGET_OPTIMIZER_ITERATIONS = 1


def is_pysr_available() -> bool:
    """Return True if pysr can be imported in the current environment."""
    try:
        # pyrefly: ignore[missing-import]
        import pysr  # noqa: F401

        return True
    except ImportError:
        return False


def _make_eval_counter_plugin():
    """Create a SymbolicRegression.jl plugin capturing exact search_state.num_evals."""
    # pyrefly: ignore[missing-import]
    from pysr import jl

    # pyrefly: ignore[missing-import]
    from pysr.plugins import AbstractPlugin

    # Define the Julia Ref and plugin struct once per process.
    if not bool(jl.seval("isdefined(Main, :_VRCEvalCounterPlugin)")):
        jl.seval(
            """
            import SymbolicRegression
            const _VRC_PYSR_EVALS = Ref{Float64}(0.0)
            struct _VRCEvalCounterPlugin <: SymbolicRegression.AbstractPlugin end
            function SymbolicRegression.on_search_end!(
                _, ::_VRCEvalCounterPlugin, search_state, dataset, options, ropt
            )
                Main._VRC_PYSR_EVALS[] = Float64(sum(sum, search_state.num_evals))
                return nothing
            end
            """
        )

    jl.seval("Main._VRC_PYSR_EVALS[] = 0.0")

    class _EvalCounterPlugin(AbstractPlugin):
        def julia_plugin(self):
            return jl.seval("_VRCEvalCounterPlugin()")

    def read_evals():
        return int(round(float(jl.seval("Main._VRC_PYSR_EVALS[]"))))

    return _EvalCounterPlugin(), read_evals


class PySRBaseline(SymbolicRegressionBaseline):
    """Adapter for pysr.PySRRegressor implementing the shared baseline interface.

    Budget rule:
        SymbolicRegression.jl checks `max_evals` at the end of each cycle.
        To stay within a few percent of the shared evaluation budget, this
        adapter runs PySR serially with a single small population
        (`populations=1`, `ncycles_per_iteration=1`) when `max_evaluations`
        is specified, and records the exact `sum(sum, search_state.num_evals)`
        via the official `on_search_end!` plugin hook.
    """

    def __init__(
        self,
        populations=8,
        population_size=20,
        niterations=40,
        ncycles_per_iteration=50,
        optimizer_iterations=2,
        maxsize=20,
        binary_operators=("+", "-", "*", "/"),
        unary_operators=("sin", "cos", "exp", "log", "sqrt"),
        random_seed=42,
        max_evaluations=None,
    ):
        super().__init__()

        if max_evaluations is not None:
            if (
                not isinstance(max_evaluations, (int, np.integer))
                or max_evaluations < 1
            ):
                raise ValueError("max_evaluations must be a positive integer or None.")
            max_evaluations = int(max_evaluations)

        self.populations = populations
        self.population_size = population_size
        self.niterations = niterations
        self.ncycles_per_iteration = ncycles_per_iteration
        self.optimizer_iterations = optimizer_iterations
        self.maxsize = maxsize
        self.binary_operators = list(binary_operators)
        self.unary_operators = list(unary_operators)
        self.random_seed = random_seed
        self.max_evaluations = max_evaluations

        self.best_rmse = None
        self.function_evaluations = None
        self.gradient_evaluations = None
        self.total_evaluations = None
        self.budget_exhausted = None
        self.depth = None
        self.peak_memory_mb = None
        self.generation_log = []

    def fit(self, X, y):
        try:
            # pyrefly: ignore[missing-import]
            from pysr import PySRRegressor
        except ImportError as exc:
            raise ImportError(
                "PySR is not installed in this Python environment "
                "(requires `pysr` and a Julia runtime). Install PySR to run PySRBaseline."
            ) from exc

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2 or X.shape[0] != len(y):
            raise ValueError("X and y must have compatible shapes.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain finite values.")

        sig_params = inspect.signature(PySRRegressor.__init__).parameters

        kwargs = {
            "populations": self.populations,
            "population_size": self.population_size,
            "niterations": self.niterations,
            "ncycles_per_iteration": self.ncycles_per_iteration,
            "optimizer_iterations": self.optimizer_iterations,
            "maxsize": self.maxsize,
            "binary_operators": self.binary_operators,
            "unary_operators": self.unary_operators,
            "random_state": self.random_seed,
            "deterministic": True,
            "parallelism": "serial",
            "verbosity": 0,
            "progress": False,
        }

        if self.max_evaluations is not None:
            # Keep per-cycle evaluation overshoot tiny so check_max_evals stops
            # strictly at or below the shared budget while staying within 5%.
            kwargs["populations"] = 1
            kwargs["population_size"] = min(
                PYSR_BUDGET_POPULATION_SIZE,
                self.population_size,
                self.max_evaluations,
            )
            kwargs["tournament_selection_n"] = max(
                1, min(3, kwargs["population_size"] - 1)
            )
            kwargs["ncycles_per_iteration"] = 1
            kwargs["optimizer_iterations"] = min(
                PYSR_BUDGET_OPTIMIZER_ITERATIONS,
                self.optimizer_iterations,
            )
            kwargs["niterations"] = max(self.niterations, self.max_evaluations)
            if "max_evals" in sig_params:
                effective_max_evals = max(1, self.max_evaluations - PYSR_BUDGET_MARGIN)
                kwargs["max_evals"] = effective_max_evals
            else:
                evals_per_iter = max(
                    1, kwargs["populations"] * kwargs["population_size"]
                )
                kwargs["niterations"] = max(
                    1, min(self.niterations, self.max_evaluations // evals_per_iter)
                )

        read_evals = None
        if "plugins" in sig_params:
            try:
                plugin, read_evals = _make_eval_counter_plugin()
                kwargs["plugins"] = [plugin]
            except Exception:
                read_evals = None

        # Drop kwargs not supported by older PySR versions (or fake test stubs).
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )
        if not accepts_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in sig_params}

        start_time = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmpdir:
            if "tempdir" in sig_params:
                kwargs["tempdir"] = tmpdir
            if "output_directory" in sig_params:
                kwargs["output_directory"] = tmpdir

            self.model = PySRRegressor(**kwargs)
            self.model.fit(X, y)

        self.runtime = time.perf_counter() - start_time

        best = self.model.get_best()
        self.expression = str(best["equation"]) if "equation" in best else str(best)
        self.complexity = int(best["complexity"]) if "complexity" in best else None

        preds = self.predict(X)
        self.best_rmse = float(np.sqrt(np.mean((preds - y) ** 2)))

        if read_evals is not None:
            exact_evals = read_evals()
            self.function_evaluations = exact_evals
            self.gradient_evaluations = 0
            self.total_evaluations = exact_evals
            self.budget_exhausted = (
                self.max_evaluations is not None
                and self.total_evaluations >= self.max_evaluations
            )
        else:
            reported_evals = getattr(self.model, "total_evals_", None)
            if reported_evals is not None:
                self.function_evaluations = int(reported_evals)
                self.gradient_evaluations = 0
                self.total_evaluations = int(reported_evals)
                self.budget_exhausted = (
                    self.max_evaluations is not None
                    and self.total_evaluations >= self.max_evaluations
                )
            else:
                self.function_evaluations = None
                self.gradient_evaluations = None
                self.total_evaluations = None
                self.budget_exhausted = None

        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")

        X = np.asarray(X, dtype=float)
        preds = np.asarray(self.model.predict(X), dtype=float).reshape(-1)
        if not np.all(np.isfinite(preds)):
            raise ValueError(
                "The discovered PySR expression produced non-finite predictions."
            )
        return preds

    def get_expression(self):
        return self.expression

    def get_complexity(self):
        return self.complexity

    def get_evaluation_count(self):
        return self.total_evaluations

    def get_result(self):
        """Return a consistent summary dictionary matching StandardGPBaseline."""
        return {
            "method": "pysr",
            "expression": self.expression,
            "complexity": self.complexity,
            "depth": self.depth,
            "runtime_seconds": self.runtime,
            "mean_generation_time_seconds": None,
            "peak_memory_mb": self.peak_memory_mb,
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
