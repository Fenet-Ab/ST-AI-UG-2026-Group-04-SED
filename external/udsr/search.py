"""Run one uDSR search inside the container.

Reads /work/train.csv (inputs, then the target, no header) and
/work/settings.json, and writes /work/result.json.
"""

import json
import time

from dso import DeepSymbolicOptimizer
from dso.library import Polynomial

INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
POWERS = {"n2": 2, "n3": 3, "n4": 4}


def variable(index):
    return "X_{}".format(index)


def polynomial(token):
    """Write a fitted polynomial with full precision."""
    if token.coef is None or len(token.coef) == 0:
        return "0.0"
    terms = []
    for coefficient, exponents in zip(token.coef, token.exponents):
        factors = [repr(float(coefficient))]
        for index, exponent in enumerate(exponents):
            if exponent == 1:
                factors.append(variable(index))
            elif exponent > 1:
                factors.append("{} ^ {}".format(variable(index), int(exponent)))
        # A coefficient of one is not a factor of the expression.
        if len(factors) > 1 and float(coefficient) == 1.0:
            factors = factors[1:]
        terms.append("(" + " * ".join(factors) + ")")
    return "(" + " + ".join(terms) + ")"


def to_infix(tokens):
    """Convert a preorder token list to an expression with infix operators."""
    token = next(tokens)
    if isinstance(token, Polynomial):
        return polynomial(token)
    if token.arity == 0:
        if token.input_var is not None:
            return variable(int(token.input_var))
        return repr(float(token.value))
    children = [to_infix(tokens) for _ in range(token.arity)]
    if token.name in INFIX:
        return "({} {} {})".format(children[0], INFIX[token.name], children[1])
    if token.name in POWERS:
        return "(({}) ^ {})".format(children[0], POWERS[token.name])
    return "{}({})".format(token.name, children[0])


def main():
    with open("/work/settings.json") as file:
        settings = json.load(file)

    generations = settings["gp_generations"]
    batch = settings["batch_size"]
    config = {
        "experiment": {"logdir": None, "seed": settings["seed"]},
        "task": {
            "task_type": "regression",
            "dataset": "/work/train.csv",
            "function_set": settings["function_set"],
            "metric": "inv_nrmse",
            "metric_params": [1.0],
            "threshold": 1e-12,
            "protected": False,
            "poly_optimizer_params": {
                "degree": settings["polynomial_degree"],
                "coef_tol": 1e-6,
                "regressor": "dso_least_squares",
                "regressor_params": {
                    "cutoff_p_value": 1.0,
                    "n_max_terms": settings["polynomial_terms"],
                    "coef_tol": 1e-6,
                },
            },
        },
        "training": {
            # One iteration costs at most batch * (generations + 1)
            # evaluations, and the limit is checked between iterations.
            "n_samples": max(
                1, settings["max_evaluations"] - batch * (generations + 1)
            ),
            "batch_size": batch,
            "epsilon": settings["epsilon"],
            "n_cores_batch": 1,
            "verbose": False,
        },
        "policy_optimizer": {
            "learning_rate": settings["learning_rate"],
            "entropy_weight": 0.03,
            "entropy_gamma": 0.7,
        },
        "gp_meld": {
            "run_gp_meld": generations > 0,
            "population_size": batch,
            "generations": generations,
            "crossover_operator": "cxOnePoint",
            "p_crossover": 0.5,
            "mutation_operator": "multi_mutate",
            "p_mutate": 0.5,
            "tournament_size": 5,
            "train_n": min(50, batch),
            "mutate_tree_max": 3,
            "verbose": False,
            "parallel_eval": False,
        },
        "prior": {
            "length": {"min_": 1, "max_": settings["max_length"], "on": True},
            "inverse": {"on": True},
            "trig": {"on": True},
            "no_inputs": {"on": True},
            "uniform_arity": {"on": True},
            "soft_length": {"loc": 10, "scale": 5, "on": True},
        },
        "postprocess": {"show_count": 0, "save_plots": False},
    }

    model = DeepSymbolicOptimizer(config)
    start = time.monotonic()
    program = model.train()["program"]
    seconds = time.monotonic() - start
    result = {
        "expression": to_infix(iter(program.traversal)),
        "evaluations": int(model.trainer.nevals),
        "seconds": seconds,
    }
    with open("/work/result.json", "w") as file:
        json.dump(result, file)


if __name__ == "__main__":
    main()
