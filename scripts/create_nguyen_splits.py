
import json
from pathlib import Path

import numpy as np


RAW_DIR = Path("data/raw/nguyen")
SPLIT_DIR = Path("data/splits/nguyen")

SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


def create_splits(name, raw_path):
    output_dir = SPLIT_DIR / name

    required_files = [
        "train.npz",
        "validation.npz",
        "test.npz",
        "split_indices.npz",
        "split_metadata.json",
    ]

    if output_dir.exists():
        existing = [
            filename
            for filename in required_files
            if (output_dir / filename).exists()
        ]

        if len(existing) == len(required_files):
            print(f"SKIPPED (complete): {name}")
            return

        if existing:
            raise FileExistsError(
                f"{name} has incomplete existing split files. "
                "Inspect before modifying."
            )

    with np.load(raw_path) as data:
        X = data["X"]
        y = data["y"]

    n_samples = len(X)

    if len(y) != n_samples:
        raise ValueError(f"{name}: X/y sample mismatch")

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: non-finite raw data")

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(n_samples)

    n_train = int(n_samples * TRAIN_RATIO)
    n_validation = int(n_samples * VALIDATION_RATIO)

    train_indices = indices[:n_train]

    validation_indices = indices[
        n_train:n_train + n_validation
    ]

    test_indices = indices[
        n_train + n_validation:
    ]

    # Verify no overlap and complete coverage.
    all_indices = np.concatenate([
        train_indices,
        validation_indices,
        test_indices,
    ])

    if len(np.unique(all_indices)) != n_samples:
        raise ValueError(f"{name}: split overlap detected")

    if not np.array_equal(
        np.sort(all_indices),
        np.arange(n_samples),
    ):
        raise ValueError(f"{name}: samples missing from splits")

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "dataset_name": name,
        "benchmark": "Nguyen",
        "random_seed": SEED,
        "n_samples": n_samples,
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
        "train_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": TEST_RATIO,
        "split_method": "Random permutation using NumPy default_rng",
    }

    # Save through temporary files.
    files = {
        "train.npz": (X[train_indices], y[train_indices]),
        "validation.npz": (
            X[validation_indices],
            y[validation_indices],
        ),
        "test.npz": (X[test_indices], y[test_indices]),
    }

    try:
        for filename, (split_X, split_y) in files.items():
            temp_path = output_dir / f"{filename}.tmp.npz"

            np.savez_compressed(
                temp_path,
                X=split_X,
                y=split_y,
            )

            temp_path.replace(output_dir / filename)

        temp_indices = output_dir / "split_indices.tmp.npz"

        np.savez_compressed(
            temp_indices,
            train=train_indices,
            validation=validation_indices,
            test=test_indices,
        )

        temp_indices.replace(output_dir / "split_indices.npz")

        temp_metadata = output_dir / "split_metadata.tmp.json"

        with temp_metadata.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        temp_metadata.replace(output_dir / "split_metadata.json")

    finally:
        for temp_path in output_dir.glob("*.tmp.npz"):
            temp_path.unlink(missing_ok=True)

        (output_dir / "split_metadata.tmp.json").unlink(
            missing_ok=True
        )

    print(
        f"CREATED {name}: "
        f"train={len(train_indices)}, "
        f"validation={len(validation_indices)}, "
        f"test={len(test_indices)}"
    )


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(RAW_DIR)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    problem_dirs = sorted(
        path for path in RAW_DIR.iterdir()
        if path.is_dir()
    )

    if len(problem_dirs) != 12:
        raise ValueError(
            f"Expected 12 Nguyen datasets, found {len(problem_dirs)}"
        )

    print("Creating Nguyen dataset splits")
    print(f"Seed: {SEED}")
    print("Ratios: 70% / 15% / 15%\n")

    for problem_dir in problem_dirs:
        raw_path = problem_dir / "data.npz"

        if not raw_path.exists():
            raise FileNotFoundError(raw_path)

        create_splits(problem_dir.name, raw_path)

    print("\nNguyen splitting completed.")


if __name__ == "__main__":
    main()
