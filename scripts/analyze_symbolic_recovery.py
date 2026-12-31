
import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


# ---------------------------------------------------------------------
# Symbols and supported mathematical functions
# ---------------------------------------------------------------------

X_SYMBOLS = {
    f"X_{i}": sp.Symbol(f"X_{i}")
    for i in range(20)
}

FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "ln": sp.log,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "exp": sp.exp,
    "abs": sp.Abs,
    "square": lambda x: x**2,
    "neg": lambda x: -x,
    "inv": lambda x: 1 / x,
}

SYMPY_LOCALS = {
    **X_SYMBOLS,
    **FUNCTIONS,
    "pi": sp.pi,
}


# gplearn function names.
GP_FUNCTIONS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "max": lambda a, b: sp.Max(a, b),
    "min": lambda a, b: sp.Min(a, b),
}


# ---------------------------------------------------------------------
# Expression normalization
# ---------------------------------------------------------------------

def normalize_expression(expression):
    """
    Normalize variable names used by different symbolic-regression tools.

    Examples:
        X0 -> X_0
        x0 -> X_0
        x1 -> X_1
        X_0 -> X_0
    """

    expression = str(expression).strip()

    # PySR variables: x0, x1, ...
    expression = re.sub(
        r"\bx(\d+)\b",
        lambda match: f"X_{match.group(1)}",
        expression,
    )

    # gplearn variables: X0, X1, ...
    expression = re.sub(
        r"\bX(\d+)\b",
        lambda match: f"X_{match.group(1)}",
        expression,
    )

    # Support caret exponent notation.
    expression = expression.replace("^", "**")

    return expression


# ---------------------------------------------------------------------
# Safe AST parser for discovered expressions
# ---------------------------------------------------------------------

def _parse_ast_node(node):
    """
    Convert a Python AST node into a SymPy expression.

    This supports nested gplearn expressions without using eval().
    """

    if isinstance(node, ast.Expression):
        return _parse_ast_node(node.body)

    # Variables and constants.
    if isinstance(node, ast.Name):

        if node.id in SYMPY_LOCALS:
            return SYMPY_LOCALS[node.id]

        raise ValueError(
            f"Unsupported variable or function name: {node.id}"
        )

    if isinstance(node, ast.Constant):

        if isinstance(node.value, (int, float)):
            return sp.Rational(str(node.value))

        raise ValueError(
            f"Unsupported constant: {node.value}"
        )

    # Binary operators.
    if isinstance(node, ast.BinOp):

        left = _parse_ast_node(node.left)
        right = _parse_ast_node(node.right)

        if isinstance(node.op, ast.Add):
            return left + right

        if isinstance(node.op, ast.Sub):
            return left - right

        if isinstance(node.op, ast.Mult):
            return left * right

        if isinstance(node.op, ast.Div):
            return left / right

        if isinstance(node.op, ast.Pow):
            return left ** right

        raise ValueError(
            f"Unsupported binary operator: {type(node.op).__name__}"
        )

    # Unary operators.
    if isinstance(node, ast.UnaryOp):

        operand = _parse_ast_node(node.operand)

        if isinstance(node.op, ast.UAdd):
            return operand

        if isinstance(node.op, ast.USub):
            return -operand

        raise ValueError(
            f"Unsupported unary operator: {type(node.op).__name__}"
        )

    # Function calls.
    if isinstance(node, ast.Call):

        if not isinstance(node.func, ast.Name):
            raise ValueError("Unsupported function-call format")

        function_name = node.func.id

        arguments = [
            _parse_ast_node(argument)
            for argument in node.args
        ]

        if node.keywords:
            raise ValueError(
                "Keyword arguments are not supported"
            )

        if function_name in GP_FUNCTIONS:

            if len(arguments) != 2:
                raise ValueError(
                    f"{function_name} expects 2 arguments"
                )

            return GP_FUNCTIONS[function_name](*arguments)

        if function_name in FUNCTIONS:

            if len(arguments) != 1:
                raise ValueError(
                    f"{function_name} expects 1 argument"
                )

            return FUNCTIONS[function_name](*arguments)

        raise ValueError(
            f"Unsupported function: {function_name}"
        )

    raise ValueError(
        f"Unsupported expression component: {type(node).__name__}"
    )


def parse_discovered_expression(expression):
    """
    Parse expressions produced by:
        - Full VRC-GP
        - Standard GP
        - Parsimony Pressure GP
        - gplearn
        - PySR
    """

    normalized = normalize_expression(expression)

    syntax_tree = ast.parse(
        normalized,
        mode="eval",
    )

    return _parse_ast_node(syntax_tree)


# ---------------------------------------------------------------------
# Ground-truth expression parser
# ---------------------------------------------------------------------

def parse_ground_truth(tokens):
    """
    Reconstruct a reference equation from ground_truth.json tokens.
    """

    # SRToolkit writes unary minus as the token "u-".
    expression = " ".join(
        "-" if token == "u-" else str(token) for token in tokens
    )

    expression = expression.replace("^", "**")

    return sp.sympify(
        expression,
        locals=SYMPY_LOCALS,
        convert_xor=True,
        rational=True,
    )


def load_ground_truth(benchmark, equation):
    path = (
        EVALUATION_DIR
        / benchmark
        / "ground_truth.json"
    )

    with path.open(encoding="utf-8") as file:
        registry = json.load(file)

    if equation not in registry:
        raise KeyError(
            f"{equation} not found in "
            f"{benchmark} ground-truth registry"
        )

    return parse_ground_truth(
        registry[equation]["ground_truth_tokens"]
    )


# ---------------------------------------------------------------------
# Numerical equivalence
# ---------------------------------------------------------------------

def _evaluate_real_array(function, arguments, sample_count):
    """
    Evaluate a symbolic expression safely.

    Returns:
        A finite float array, or None if evaluation is invalid.
    """

    with np.errstate(all="ignore"):
        values = np.asarray(
            function(*arguments)
        )

    # A symbolic constant may return a scalar.
    try:
        values = np.broadcast_to(
            values,
            (sample_count,),
        )
    except ValueError:
        return None

    # Check complex values before converting to float.
    if np.iscomplexobj(values):

        imaginary_part = np.imag(values)

        if np.any(np.abs(imaginary_part) > 1e-12):
            return None

        values = np.real(values)

    try:
        values = np.asarray(
            values,
            dtype=float,
        )
    except (TypeError, ValueError, OverflowError):
        return None

    if not np.isfinite(values).all():
        return None

    return values


def calculate_numerical_equivalence(
    discovered,
    reference,
    benchmark,
    equation,
):
    """
    Compare discovered and reference equations on the fixed test split.

    This measures equation-level numerical equivalence, not model
    prediction error against noisy training targets.
    """

    test_path = (
        SPLITS_DIR
        / benchmark
        / equation
        / "test.npz"
    )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test split not found: {test_path}"
        )

    with np.load(test_path) as test:
        X = np.asarray(
            test["X"],
            dtype=float,
        )

    if X.ndim != 2:
        raise ValueError(
            f"Expected 2D test input X, got shape {X.shape}"
        )

    if X.shape[1] > len(X_SYMBOLS):
        raise ValueError(
            f"Equation has {X.shape[1]} variables, "
            f"but only {len(X_SYMBOLS)} symbols are defined"
        )

    variables = [
        X_SYMBOLS[f"X_{i}"]
        for i in range(X.shape[1])
    ]

    discovered_function = sp.lambdify(
        variables,
        discovered,
        modules="numpy",
    )

    reference_function = sp.lambdify(
        variables,
        reference,
        modules="numpy",
    )

    arguments = [
        X[:, i]
        for i in range(X.shape[1])
    ]

    predicted = _evaluate_real_array(
        discovered_function,
        arguments,
        len(X),
    )

    expected = _evaluate_real_array(
        reference_function,
        arguments,
        len(X),
    )

    if predicted is None or expected is None:
        return float("inf")

    rmse = np.sqrt(
        np.mean((predicted - expected) ** 2)
    )

    reference_std = float(
        np.std(expected)
    )

    return float(
        rmse / max(reference_std, 1e-12)
    )


# ---------------------------------------------------------------------
# Analyze one discovered expression
# ---------------------------------------------------------------------

def analyze_expression(row):

    benchmark = str(
        row["benchmark"]
    ).lower()

    equation = str(
        row["equation"]
    )

    try:

        discovered = parse_discovered_expression(
            row["expression"]
        )

        reference = load_ground_truth(
            benchmark,
            equation,
        )

        difference = sp.simplify(
            sp.together(
                discovered - reference
            )
        )

        exact = bool(
            difference == 0
        )

        equivalence_nrmse = calculate_numerical_equivalence(
            discovered,
            reference,
            benchmark,
            equation,
        )

        return {
            "exact_symbolic": exact,
            "equivalence_nrmse": equivalence_nrmse,
            "equivalent_1e-6": (
                equivalence_nrmse <= 1e-6
            ),
            "equivalent_1e-3": (
                equivalence_nrmse <= 1e-3
            ),
            "analysis_error": "",
        }

    except Exception as error:

        return {
            "exact_symbolic": False,
            "equivalence_nrmse": float("inf"),
            "equivalent_1e-6": False,
            "equivalent_1e-3": False,
            "analysis_error": repr(error),
        }


# ---------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------

def finite_mean(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    finite_values = values[
        np.isfinite(values)
    ]

    if len(finite_values) == 0:
        return float("inf")

    return float(
        finite_values.mean()
    )


def invalid_count(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    return int(
        (~np.isfinite(values)).sum()
    )


def print_summary(detailed):

    print("\nOverall symbolic recovery:")

    overall = detailed.groupby("method").agg(
        runs=("equation", "count"),
        exact_recovery=(
            "exact_symbolic",
            "sum",
        ),
        numerical_recovery=(
            "equivalent_1e-6",
            "sum",
        ),
        approximate_recovery=(
            "equivalent_1e-3",
            "sum",
        ),
        mean_equivalence_nrmse=(
            "equivalence_nrmse",
            finite_mean,
        ),
        invalid_numerical_runs=(
            "equivalence_nrmse",
            invalid_count,
        ),
    )

    print(overall.to_string())

    print("\nRecovery by benchmark and method:")

    by_benchmark = detailed.groupby(
        ["benchmark", "method"]
    ).agg(
        runs=("equation", "count"),
        exact_recovery=(
            "exact_symbolic",
            "sum",
        ),
        numerical_recovery=(
            "equivalent_1e-6",
            "sum",
        ),
        approximate_recovery=(
            "equivalent_1e-3",
            "sum",
        ),
        invalid_numerical_runs=(
            "equivalence_nrmse",
            invalid_count,
        ),
    )

    print(by_benchmark.to_string())

    print("\nRecovery by noise level and method:")

    by_noise = detailed.groupby(
        ["noise_sigma", "method"]
    ).agg(
        runs=("equation", "count"),
        exact_recovery=(
            "exact_symbolic",
            "sum",
        ),
        numerical_recovery=(
            "equivalent_1e-6",
            "sum",
        ),
        approximate_recovery=(
            "equivalent_1e-3",
            "sum",
        ),
        invalid_numerical_runs=(
            "equivalence_nrmse",
            invalid_count,
        ),
    )

    print(by_noise.to_string())


# ---------------------------------------------------------------------
# Analyze benchmark CSV
# ---------------------------------------------------------------------

def analyze_file(input_path, output_path):

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    if not input_path.exists():
        raise FileNotFoundError(
            input_path
        )

    df = pd.read_csv(input_path)

    required = {
        "status",
        "benchmark",
        "equation",
        "method",
        "expression",
        "noise_sigma",
        "seed",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    successful = df[
        df["status"] == "success"
    ].copy()

    print(
        "Successful benchmark runs:",
        len(successful),
    )

    analyses = pd.DataFrame(
        [
            analyze_expression(row)
            for _, row in successful.iterrows()
        ],
        index=successful.index,
    )

    detailed = successful.join(
        analyses
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    detailed.to_csv(
        output_path,
        index=False,
    )

    print_summary(detailed)

    errors = detailed[
        detailed["analysis_error"] != ""
    ]

    print(
        "\nAnalysis errors:",
        len(errors),
    )

    if len(errors):

        print(
            errors[
                [
                    "benchmark",
                    "equation",
                    "method",
                    "expression",
                    "analysis_error",
                ]
            ].head(30).to_string(index=False)
        )

    print(
        "\nDetailed recovery results saved:",
        output_path,
    )

    return detailed


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Analyze symbolic equation recovery."
    )

    parser.add_argument(
        "--input",
        default=(
            "results/step8_parallel_test/"
            "baseline_results.csv"
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "results/step8_parallel_test/"
            "symbolic_recovery.csv"
        ),
    )

    args = parser.parse_args()

    analyze_file(
        args.input,
        args.output,
    )


if __name__ == "__main__":
    main()
