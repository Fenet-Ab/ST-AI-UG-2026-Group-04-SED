import json
import re
from pathlib import Path

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    convert_xor,
)

REGISTRY_FILE = Path("data/evaluation/feynman/ground_truth.json")
RAW_DIR = Path("data/raw/feyman")

TRANSFORMATIONS = standard_transformations + (convert_xor,)

def build_expression(tokens):
    

    # Convert the benchmark's unary-minus token to Python/SymPy minus.
    tokens = ["-" if token == "u-" else token for token in tokens]

    expression = " ".join(tokens)

    variables = sorted(
        {
            int(index)
            for index in re.findall(r"X_(\d+)", expression)
        }
    )

    symbols = {
        f"X_{index}": sp.Symbol(f"X_{index}")
        for index in variables
    }

    local_symbols = {
        **symbols,
        "sin": sp.sin,
        "cos": sp.cos,
        "arcsin": sp.asin,
        "sqrt": sp.sqrt,
        "exp": sp.exp,
        "ln": sp.log,
        "tanh": sp.tanh,
        "pi": sp.pi,
    }

    parsed = parse_expr(
        expression,
        local_dict=local_symbols,
        transformations=TRANSFORMATIONS,
    )

    return parsed, variables, symbols


def validate_equation(name, item):
    data_path = RAW_DIR / name / "data.npz"

    if not data_path.exists():
        raise FileNotFoundError(data_path)

    with np.load(data_path) as data:
        X = data["X"]
        y = data["y"]

    expression, variable_indices, symbols = build_expression(
        item["ground_truth_tokens"]
    )

    if X.shape[1] != item["number_of_variables"]:
        raise ValueError(
            f"Variable count mismatch: X has {X.shape[1]} columns, "
            f"registry says {item['number_of_variables']}"
        )

    function = sp.lambdify(
        [symbols[f"X_{i}"] for i in variable_indices],
        expression,
        modules=[
            {
                "arcsin": np.arcsin,
                "ln": np.log,
                "tanh": np.tanh,
            },
            "numpy",
        ],
    )

    with np.errstate(all="ignore"):
        prediction = np.asarray(
            function(*[X[:, i] for i in variable_indices])
        )

    prediction = np.broadcast_to(prediction, y.shape)

    finite = np.isfinite(prediction) & np.isfinite(y)

    if not np.all(finite):
        return {
            "passed": False,
            "reason": f"Non-finite values: {np.sum(~finite)}",
        }

    absolute_errors = np.abs(prediction - y)
    max_absolute_error = float(np.max(absolute_errors))

    scale = max(float(np.max(np.abs(y))), 1e-12)
    max_relative_error = max_absolute_error / scale

    passed = np.allclose(
        prediction,
        y,
        rtol=1e-7,
        atol=1e-9,
    )

    return {
        "passed": bool(passed),
        "max_absolute_error": max_absolute_error,
        "max_relative_error": max_relative_error,
    }


def main():
    with open(REGISTRY_FILE, encoding="utf-8") as f:
        registry = json.load(f)

    passed = []
    failed = []

    print(f"Validating {len(registry)} Feynman equations...\n")

    for name, item in registry.items():
        try:
            result = validate_equation(name, item)

            if result["passed"]:
                passed.append(name)
                print(
                    f"[PASS] {name:12s} "
                    f"max_abs={result['max_absolute_error']:.3e}"
                )
            else:
                failed.append((name, result))
                print(f"[FAIL] {name}: {result}")

        except Exception as error:
            failed.append((name, str(error)))
            print(f"[ERROR] {name}: {error}")

    print("\n" + "=" * 55)
    print(f"Total equations: {len(registry)}")
    print(f"Passed:          {len(passed)}")
    print(f"Failed:          {len(failed)}")

    if failed:
        print("\nFailed equations:")
        for name, reason in failed:
            print(f"  {name}: {reason}")

    if not failed:
        print("\nSUCCESS: All ground-truth formulas match their raw data.")


if __name__ == "__main__":
    main()