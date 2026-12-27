"""Create a test split outside the training range for every known equation.

Each input is drawn uniformly from [max, max + EXTENSION * (max - min)], where
min and max are taken over the training inputs. The target comes from the
ground-truth equation. Points where the equation is undefined (for example
arcsin beyond 1) are redrawn. An equation that is undefined on the whole
region gets no split and is listed in the summary.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_symbolic_recovery import load_ground_truth
from src.vrc_gp.data_loader import (
    DATA_DIRS,
    GROUND_TRUTH_BENCHMARKS,
    list_problems,
)

EXTENSION = 0.5
SAMPLES = 1500
MAX_DRAWS = 40
SEED = 42


def ground_truth_function(benchmark, name, n_features):
    symbols = [sp.Symbol(f"X_{i}") for i in range(n_features)]
    function = sp.lambdify(symbols, load_ground_truth(benchmark, name), "numpy")

    def evaluate(X):
        with np.errstate(all="ignore"):
            values = function(*(X[:, i] for i in range(n_features)))
        values = np.broadcast_to(values, (len(X),))
        if np.iscomplexobj(values):
            values = np.where(np.abs(values.imag) < 1e-12, values.real, np.nan)
        return np.asarray(values, dtype=float)

    return evaluate


def create_split(benchmark, name):
    folder = DATA_DIRS[benchmark] / name
    with np.load(folder / "train.npz") as data:
        X_train, y_train = data["X"], data["y"].reshape(-1)

    target = ground_truth_function(benchmark, name, X_train.shape[1])

    # The equation must reproduce the stored training targets.
    error = np.max(np.abs(target(X_train[:500]) - y_train[:500]))
    if not error <= 1e-6 * max(1.0, float(np.max(np.abs(y_train[:500])))):
        raise ValueError(f"ground truth disagrees with data (error {error:.3g})")

    low, high = X_train.min(axis=0), X_train.max(axis=0)
    rng = np.random.default_rng(SEED)
    kept_X, kept_y, kept = [], [], 0

    for _ in range(MAX_DRAWS):
        X = rng.uniform(
            high, high + EXTENSION * (high - low), (SAMPLES, len(high))
        )
        y = target(X)
        defined = np.isfinite(y)
        kept_X.append(X[defined])
        kept_y.append(y[defined])
        kept += int(defined.sum())
        if kept >= SAMPLES:
            break

    if kept < SAMPLES:
        return False

    np.savez_compressed(
        folder / "extrapolation.npz",
        X=np.concatenate(kept_X)[:SAMPLES],
        y=np.concatenate(kept_y)[:SAMPLES],
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--benchmarks", nargs="+", default=list(GROUND_TRUTH_BENCHMARKS),
        choices=GROUND_TRUTH_BENCHMARKS,
    )
    args = parser.parse_args()

    for benchmark in args.benchmarks:
        created, undefined, failed = 0, [], []
        for name in list_problems(benchmark):
            try:
                if create_split(benchmark, name):
                    created += 1
                else:
                    undefined.append(name)
            except Exception as exc:
                failed.append(f"{name}: {exc}")
        print(f"{benchmark}: created {created}, undefined outside {undefined}")
        for message in failed:
            print("  FAILED", message)


if __name__ == "__main__":
    main()
