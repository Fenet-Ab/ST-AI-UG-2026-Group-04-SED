"""Results of methods that run in a container."""

import numpy as np

from src.vrc_gp.baselines.container import ContainerBaseline
from src.vrc_gp.expression.evaluator import evaluate
from src.vrc_gp.expression.parser import parse_expression


def test_long_sum_can_be_read_back():
    class LongSum(ContainerBaseline):
        method = "long sum"

        def write_input(self, folder, X, y):
            pass

        def _run(self, folder):
            terms = " + ".join(f"({i + 0.5} * X_0)" for i in range(300))
            return {"expression": terms, "seconds": 0.0, "evaluations": 1}

    X = np.linspace(0.0, 1.0, 5)[:, None]
    model = LongSum(0, 10, 1).fit(X, 45000.0 * X[:, 0])
    assert model.best_rmse < 1e-6
    assert parse_expression(model.expression).size() == model.complexity


def test_eulers_number_is_a_constant():
    # SymPy, which AI Feynman uses, writes exp(1) as E.
    tree = parse_expression("E*X_0")
    np.testing.assert_allclose(evaluate(tree, np.array([[2.0]])), [2 * np.e])
