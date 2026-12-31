"""PySR baseline adapter implementing SymbolicRegressionBaseline."""

import inspect
import tempfile
import time
import numpy as np

from .base import SymbolicRegressionBaseline
from .operator_set import PYSR_BINARY, PYSR_UNARY


# SymbolicRegression.jl checks max_evals between cycles, so a run can exceed
# its limit slightly. The limit passed to it is reduced by this fraction.
PYSR_BUDGET_MARGIN = 0.05

SI_UNITS = ("m", "kg", "s", "A", "K", "mol", "cd")


def unit_string(dimension):
    """Write a seven-component SI vector as a PySR unit string."""
    parts = [
        f"{unit}^({float(power):g})" if float(power) % 1 else
        f"{unit}^{int(power)}"
        for unit, power in zip(SI_UNITS, dimension)
        if float(power) != 0.0
    ]
    return " * ".join(parts)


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
    """Adapter for pysr.PySRRegressor implementing the shared interface.

    The amount of work between migrations is scaled to the evaluation budget:
    with P populations of size S and tournament size K, one cycle costs about
    P * S / K evaluations, and ncycles_per_iteration is chosen so that the
    budget covers about target_iterations iterations. search_options are
    passed to PySRRegressor unchanged; every option not given keeps PySR's own
    default. The exact evaluation count is read from search_state.num_evals
    through the on_search_end! plugin hook.

    When variable_dimensions and target_dimension are supplied, PySR's own
    dimensional analysis is enabled, with dimensionless constants as in
    VRC-GP.
    """

    def __init__(
        self,
        populations=4,
        population_size=27,
        tournament_size=15,
        maxsize=30,
        target_iterations=20,
        search_options=None,
        random_seed=42,
        max_evaluations=10_000,
        variable_dimensions=None,
        target_dimension=None,
    ):
        super().__init__()

        if (
            not isinstance(max_evaluations, (int, np.integer))
            or max_evaluations < 1
        ):
            raise ValueError("max_evaluations must be a positive integer.")

        if (variable_dimensions is None) != (target_dimension is None):
            raise ValueError(
                "variable_dimensions and target_dimension go together."
            )

        self.populations = populations
        self.population_size = population_size
        self.tournament_size = tournament_size
        self.maxsize = maxsize
        self.target_iterations = target_iterations
        self.search_options = dict(search_options or {})
        self.random_seed = random_seed
        self.max_evaluations = int(max_evaluations)
        self.variable_dimensions = variable_dimensions
        self.target_dimension = target_dimension

        self.best_rmse = None
        self.function_evaluations = None
        self.gradient_evaluations = None
        self.total_evaluations = None
        self.budget_exhausted = None
        self.depth = None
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

        evaluations_per_cycle = self.populations * max(
            1, round(self.population_size / self.tournament_size)
        )
        cycles = max(1, round(
            self.max_evaluations
            / (self.target_iterations * evaluations_per_cycle)
        ))

        kwargs = {
            "populations": self.populations,
            "population_size": self.population_size,
            "tournament_selection_n": self.tournament_size,
            "ncycles_per_iteration": cycles,
            # The evaluation budget is the only stopping rule.
            "niterations": self.max_evaluations,
            "max_evals": max(
                1, int(self.max_evaluations * (1.0 - PYSR_BUDGET_MARGIN))
            ),
            "maxsize": self.maxsize,
            "binary_operators": list(PYSR_BINARY),
            "unary_operators": list(PYSR_UNARY),
            "random_state": self.random_seed,
            "deterministic": True,
            "parallelism": "serial",
            "verbosity": 0,
            "progress": False,
            **self.search_options,
        }

        fit_kwargs = {}
        if self.variable_dimensions is not None:
            kwargs["dimensionless_constants_only"] = True
            fit_kwargs = {
                "X_units": [unit_string(d) for d in self.variable_dimensions],
                "y_units": unit_string(self.target_dimension),
            }

        read_evals = None
        if "plugins" in sig_params:
            try:
                plugin, read_evals = _make_eval_counter_plugin()
                kwargs["plugins"] = [plugin]
            except Exception:
                read_evals = None

        # Drop kwargs not supported by older PySR versions (or fake test stubs).
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig_params.values()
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
            self.model.fit(X, y, **fit_kwargs)

        self.runtime = time.perf_counter() - start_time

        best = self.model.get_best()
        self.expression = str(best["equation"]) if "equation" in best else str(best)
        self.complexity = (
            int(best["complexity"]) if "complexity" in best else None
        )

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
