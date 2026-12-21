
import json
from pathlib import Path

import numpy as np
import sympy as sp

from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    convert_xor,
)


RAW_DIR = Path("data/raw/nguyen")

GROUND_TRUTH_FILE = Path(
    "data/evaluation/nguyen/ground_truth.json"
)

ATOL = 1e-10
RTOL = 1e-10

TRANSFORMATIONS = standard_transformations + (convert_xor,)


def validate_problem(name, equation):
    raw_path = RAW_DIR / name / "data.npz"

    if not raw_path.exists():
        raise FileNotFoundError(raw_path)

    with np.load(raw_path) as data:
        X = data["X"]
        y = data["y"]

    number_of_variables = equation["number_of_variables"]

    symbols = sp.symbols(
        " ".join(
            f"X_{i}" for i in range(number_of_variables)
        )
    )

    if number_of_variables == 1:
        symbols = (symbols,) if not isinstance(symbols, tuple) else symbols

    local_dict = {
        f"X_{i}": symbols[i]
        for i in range(number_of_variables)
    }

    local_dict.update({
        "sin": sp.sin,
        "cos": sp.cos,
        "sqrt": sp.sqrt,
        "ln": sp.log,
    })

    expression_string = " ".join(
        equation["ground_truth_tokens"]
    )

    expression = parse_expr(
        expression_string,
        local_dict=local_dict,
        transformations=TRANSFORMATIONS,
    )

    predicted_function = sp.lambdify(
        symbols,
        expression,
        modules="numpy",
    )

    arguments = tuple(
        X[:, i] for i in range(number_of_variables)
    )

    predicted_y = np.asarray(
        predicted_function(*arguments),
        dtype=np.float64,
    )

    if predicted_y.ndim == 0:
        predicted_y = np.full_like(y, predicted_y)

    if predicted_y.shape != y.shape:
        raise ValueError(
            f"{name}: predicted shape {predicted_y.shape}, "
            f"expected {y.shape}"
        )

    if not np.isfinite(predicted_y).all():
        raise ValueError(
            f"{name}: symbolic expression produced non-finite values"
        )

    max_error = float(np.max(np.abs(predicted_y - y)))

    passed = np.allclose(
        predicted_y,
        y,
        atol=ATOL,
        rtol=RTOL,
    )

    if not passed:
        raise AssertionError(
            f"{name}: numerical validation failed. "
            f"Maximum absolute error: {max_error}"
        )

    print(
        f"PASS {name:12} "
        f"max_absolute_error={max_error:.3e}"
    )

    return max_error


def main():
    if not GROUND_TRUTH_FILE.exists():
        raise FileNotFoundError(GROUND_TRUTH_FILE)

    with GROUND_TRUTH_FILE.open(encoding="utf-8") as file:
        ground_truth = json.load(file)

    if len(ground_truth) != 12:
        raise ValueError(
            f"Expected 12 equations, found {len(ground_truth)}"
        )

    print("Validating Nguyen ground-truth equations")
    print(f"Absolute tolerance: {ATOL}")
    print(f"Relative tolerance: {RTOL}\n")

    errors = {}

    for name, equation in ground_truth.items():
        errors[name] = validate_problem(name, equation)

    print("\n" + "=" * 55)
    print("VALIDATION SUMMARY")
    print("=" * 55)
    print(f"Problems validated: {len(errors)}")
    print(f"Problems passed:    {len(errors)}")
    print(f"Maximum error:      {max(errors.values()):.3e}")
    print("\nAll Nguyen ground-truth equations validated.")


if __name__ == "__main__":
    main()
