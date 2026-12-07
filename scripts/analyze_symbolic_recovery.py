import numpy as np
import pandas as pd
import sympy as sp
from pathlib import Path


SYMBOLS = {f"X_{i}": sp.Symbol(f"X_{i}") for i in range(10)}
SYMBOLS["pi"] = sp.pi

GROUND_TRUTH = {
    "I.12.1": "X_0 * X_1",
    "I.14.3": "X_0 * X_1 * X_2",
    "I.14.4": "0.5 * X_0 * X_1**2",
    "I.39.1": "1.5 * X_0 * X_1",
    "II.3.24": "X_0 / (4 * pi * X_1**2)",
    "II.38.14": "X_0 / (2 * (1 + X_1))",
}


def analyze_expression(row):
    dataset = row["dataset"]
    try:
        discovered = sp.sympify(str(row["equation"]), locals=SYMBOLS)
        reference = sp.sympify(GROUND_TRUTH[dataset], locals=SYMBOLS)
        difference = sp.simplify(sp.together(discovered - reference))
        exact = difference == 0

        test = np.load(Path(f"data/splits/feynman/{dataset}/test.npz"))
        X = test["X"]
        y = test["y"]
        variables = [SYMBOLS[f"X_{i}"] for i in range(X.shape[1])]

        discovered_function = sp.lambdify(variables, discovered, modules="numpy")
        reference_function = sp.lambdify(variables, reference, modules="numpy")
        arguments = [X[:, i] for i in range(X.shape[1])]

        with np.errstate(all="ignore"):
            predictions = np.asarray(discovered_function(*arguments), dtype=float)
            reference_predictions = np.asarray(reference_function(*arguments), dtype=float)

        predictions = np.broadcast_to(predictions, y.shape)
        reference_predictions = np.broadcast_to(reference_predictions, y.shape)

        if not np.isfinite(predictions).all() or not np.isfinite(reference_predictions).all():
            nrmse = float("inf")
        else:
            rmse = np.sqrt(np.mean((predictions - reference_predictions) ** 2))
            nrmse = rmse / max(np.std(reference_predictions), 1e-12)

        return {
            "exact_symbolic": bool(exact),
            "equivalence_nrmse": float(nrmse),
            "equivalent_1e-6": bool(nrmse <= 1e-6),
            "equivalent_1e-3": bool(nrmse <= 1e-3),
            "analysis_error": "",
        }
    except Exception as error:
        return {
            "exact_symbolic": False,
            "equivalence_nrmse": float("inf"),
            "equivalent_1e-6": False,
            "equivalent_1e-3": False,
            "analysis_error": str(error),
        }


files = [
    "results/noise_feynman_repeated_v2.csv",
    "results/ablation_feynman_repeated.csv",
]
all_results = []

for filename in files:
    path = Path(filename)
    if not path.exists():
        print(f"\nFile not found: {filename}")
        continue

    df = pd.read_csv(path)
    df = df[df["status"] == "success"].copy()
    print(f"\n{'=' * 65}")
    print(f"FILE: {filename}")
    print("Successful experiments:", len(df))

    # DataFrame.apply(axis=1) returns a Series when the row function returns dictionaries.
    # Convert that Series of dictionaries into a real DataFrame before assigning columns.
    result_series = df.apply(analyze_expression, axis=1)
    results = pd.DataFrame(result_series.tolist(), index=df.index)

    df = df.join(results)
    df["experiment_file"] = filename
    all_results.append(df)

    print("\nRecovery summary:")
    summary = (
        df.groupby("method")
        .agg(
            experiments=("equation", "count"),
            exact=("exact_symbolic", "sum"),
            approximate_1e6=("equivalent_1e-6", "sum"),
            approximate_1e3=("equivalent_1e-3", "sum"),
        )
        .reset_index()
    )
    print(summary.to_string(index=False))

    print("\nDataset-level recovery:")
    dataset_summary = (
        df.groupby(["dataset", "method"])
        .agg(
            exact=("exact_symbolic", "sum"),
            equivalent_1e3=("equivalent_1e-3", "sum"),
            total=("equation", "count"),
            mean_nrmse=("equivalence_nrmse", "mean"),
        )
        .reset_index()
    )
    print(dataset_summary.to_string(index=False))

    errors = df[df["analysis_error"] != ""]
    if len(errors):
        print("\nExpressions that could not be analyzed:")
        print(errors[["dataset", "method", "equation", "analysis_error"]].to_string(index=False))


if all_results:
    combined = pd.concat(all_results, ignore_index=True)
    output = Path("results/symbolic_recovery_analysis.csv")
    combined.to_csv(output, index=False)
    print(f"\nDetailed results saved to: {output}")

print("\nSYMBOLIC RECOVERY ANALYSIS COMPLETE")
