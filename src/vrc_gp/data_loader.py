"""Shared data loader for Feynman and Nguyen symbolic equation benchmarks."""

import hashlib
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIRS = {
    "feynman": PROJECT_ROOT / "data" / "splits" / "feynman",
    "nguyen": PROJECT_ROOT / "data" / "splits" / "nguyen",
}

# Backward-compatible constant for existing Feynman code.
FEYNMAN_DATA_DIR = DATA_DIRS["feynman"]


def _stable_problem_seed(name, seed):
    """Create a reproducible seed specific to a problem and experiment."""
    name_hash = int.from_bytes(
        hashlib.sha256(name.encode("utf-8")).digest()[:4],
        byteorder="little",
    )
    return np.random.SeedSequence([int(seed), name_hash])


def _load_split(path):
    """Load and validate one train/validation/test split."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        if "X" not in data or "y" not in data:
            raise ValueError(f"Split must contain X and y: {path}")

        X = np.asarray(data["X"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.float64).reshape(-1)

    if X.ndim != 2:
        raise ValueError(f"Expected 2D X in {path}, got shape {X.shape}")

    if len(X) != len(y):
        raise ValueError(f"X and y lengths differ in {path}")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError(f"Non-finite values found in {path}")

    return X, y


def load_problem(name, sigma, seed, benchmark="feynman"):
    """
    Load a benchmark problem and create reproducible noisy training targets.

    Args:
        name: Problem name, e.g. "I.12.1" or "Nguyen-1".
        sigma: Relative Gaussian noise level (0.05 = 5%).
        seed: Experiment random seed.
        benchmark: "feynman" or "nguyen". Defaults to "feynman".

    Returns:
        Dictionary containing clean train, validation and test splits,
        noisy training targets, and noise information.

    Noise is added only to training targets. Original files are unchanged.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Problem name must be a non-empty string.")

    if benchmark not in DATA_DIRS:
        raise ValueError(
            f"Unknown benchmark '{benchmark}'. "
            f"Choose from: {', '.join(DATA_DIRS)}"
        )

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be a finite, non-negative number.")

    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")

    dataset_dir = DATA_DIRS[benchmark] / name

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Problem not found: {dataset_dir}")

    X_train, y_train = _load_split(dataset_dir / "train.npz")
    X_validation, y_validation = _load_split(
        dataset_dir / "validation.npz"
    )
    X_test, y_test = _load_split(dataset_dir / "test.npz")

    # Keep the existing convention: noise is relative to the full
    # training-target standard deviation.
    noise_std = float(sigma * np.std(y_train))

    rng = np.random.default_rng(_stable_problem_seed(name, seed))
    noise = rng.normal(loc=0.0, scale=noise_std, size=y_train.shape)
    noisy_train_targets = y_train + noise

    return {
        "train": (X_train, y_train),
        "noisy_train_targets": noisy_train_targets,
        "validation": (X_validation, y_validation),
        "test": (X_test, y_test),
        "noise_std": noise_std,
        "noise_level": float(sigma),
        "seed": int(seed),
        "name": name,
        "benchmark": benchmark,
    }
