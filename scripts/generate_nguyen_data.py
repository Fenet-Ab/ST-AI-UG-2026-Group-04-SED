
import json
from pathlib import Path

import numpy as np


# --------------------------------------------------
# Configuration
# --------------------------------------------------

OUTPUT_DIR = Path("data/raw/nguyen")

N_SAMPLES = 10_000
SEED = 42
DTYPE = np.float64


# --------------------------------------------------
# Nguyen benchmark definitions
# --------------------------------------------------

PROBLEMS = {
    "Nguyen-1": {
        "formula": "x^3 + x^2 + x",
        "domain": [(-1.0, 1.0)],
        "function": lambda x: x**3 + x**2 + x,
    },
    "Nguyen-2": {
        "formula": "x^4 + x^3 + x^2 + x",
        "domain": [(-1.0, 1.0)],
        "function": lambda x: x**4 + x**3 + x**2 + x,
    },
    "Nguyen-3": {
        "formula": "x^5 + x^4 + x^3 + x^2 + x",
        "domain": [(-1.0, 1.0)],
        "function": lambda x: x**5 + x**4 + x**3 + x**2 + x,
    },
    "Nguyen-4": {
        "formula": "x^6 + x^5 + x^4 + x^3 + x^2 + x",
        "domain": [(-1.0, 1.0)],
        "function": lambda x: x**6 + x**5 + x**4 + x**3 + x**2 + x,
    },
    "Nguyen-5": {
        "formula": "sin(x^2) * cos(x) - 1",
        "domain": [(-1.0, 1.0)],
        "function": lambda x: np.sin(x**2) * np.cos(x) - 1,
    },
    "Nguyen-6": {
        "formula": "sin(x) + sin(x + x^2)",
        "domain": [(-1.0, 1.0)],
        "function": lambda x: np.sin(x) + np.sin(x + x**2),
    },
    "Nguyen-7": {
        "formula": "ln(x + 1) + ln(x^2 + 1)",
        "domain": [(0.0, 2.0)],
        "function": lambda x: np.log(x + 1) + np.log(x**2 + 1),
    },
    "Nguyen-8": {
        "formula": "sqrt(x)",
        "domain": [(0.0, 4.0)],
        "function": lambda x: np.sqrt(x),
    },
    "Nguyen-9": {
        "formula": "sin(x) + sin(y^2)",
        "domain": [(0.0, 1.0), (0.0, 1.0)],
        "function": lambda x, y: np.sin(x) + np.sin(y**2),
    },
    "Nguyen-10": {
        "formula": "2 * sin(x) * cos(y)",
        "domain": [(0.0, 1.0), (0.0, 1.0)],
        "function": lambda x, y: 2 * np.sin(x) * np.cos(y),
    },
    "Nguyen-11": {
        "formula": "x^y",
        "domain": [(0.0, 1.0), (0.0, 1.0)],
        "function": lambda x, y: np.power(x, y),
    },
    "Nguyen-12": {
        "formula": "x^4 - x^3 + 0.5*y^2 - y",
        "domain": [(0.0, 1.0), (0.0, 1.0)],
        "function": lambda x, y: x**4 - x**3 + 0.5 * y**2 - y,
    },
}


# --------------------------------------------------
# Generate one problem
# --------------------------------------------------

def generate_problem(name, config, seed):
    rng = np.random.default_rng(seed)

    dimensions = len(config["domain"])

    columns = []

    for lower, upper in config["domain"]:
        values = rng.uniform(
            lower,
            upper,
            size=N_SAMPLES,
        )
        columns.append(values)

    X = np.column_stack(columns).astype(DTYPE)

    if dimensions == 1:
        y = config["function"](X[:, 0])
    else:
        y = config["function"](X[:, 0], X[:, 1])

    y = np.asarray(y, dtype=DTYPE)

    if X.shape != (N_SAMPLES, dimensions):
        raise ValueError(f"{name}: unexpected input shape {X.shape}")

    if y.shape != (N_SAMPLES,):
        raise ValueError(f"{name}: unexpected output shape {y.shape}")

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: generated non-finite values")

    return X, y


# --------------------------------------------------
# Save one problem safely
# --------------------------------------------------

def save_problem(name, config, seed):
    problem_dir = OUTPUT_DIR / name

    data_path = problem_dir / "data.npz"
    metadata_path = problem_dir / "metadata.json"

    if data_path.exists() or metadata_path.exists():
        print(f"SKIPPED (existing files): {name}")
        return

    X, y = generate_problem(name, config, seed)

    problem_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "dataset_name": name,
        "benchmark": "Nguyen",
        "benchmark_version": "12-problem suite",
        "source": "Local NumPy generation",
        "n_samples": N_SAMPLES,
        "n_features": X.shape[1],
        "X_shape": list(X.shape),
        "y_shape": list(y.shape),
        "data_type": str(X.dtype),
        "seed": seed,
        "original_equation": config["formula"],
        "input_variables": [
            f"X_{i}" for i in range(X.shape[1])
        ],
        "input_domain": [
            list(domain) for domain in config["domain"]
        ],
        "input_ranges": [
            [float(X[:, i].min()), float(X[:, i].max())]
            for i in range(X.shape[1])
        ],
        "output_range": [
            float(y.min()),
            float(y.max()),
        ],
        "data_file": "data.npz",
    }

    # Write temporary files first, then rename.
    temp_data = problem_dir / "data.tmp.npz"
    temp_metadata = problem_dir / "metadata.tmp.json"

    try:
        np.savez_compressed(temp_data, X=X, y=y)

        with temp_metadata.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        # Do not replace files that appeared during generation.
        if data_path.exists() or metadata_path.exists():
            raise FileExistsError(
                f"{name}: destination files appeared during generation"
            )

        temp_data.replace(data_path)
        temp_metadata.replace(metadata_path)

    finally:
        temp_data.unlink(missing_ok=True)
        temp_metadata.unlink(missing_ok=True)

    print(
        f"CREATED {name}: "
        f"X={X.shape}, y={y.shape}, "
        f"range=({y.min():.6f}, {y.max():.6f})"
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating Nguyen benchmark datasets")
    print(f"Samples per problem: {N_SAMPLES}")
    print(f"Random seed: {SEED}")
    print(f"Number of problems: {len(PROBLEMS)}")
    print()

    for name, config in PROBLEMS.items():
        save_problem(name, config, SEED)

    print("\nRaw data generation finished.")


if __name__ == "__main__":
    main()
