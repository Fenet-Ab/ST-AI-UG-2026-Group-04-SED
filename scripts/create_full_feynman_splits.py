
import json
from pathlib import Path

import numpy as np


RAW_DIR = Path("data/raw/feyman")
SPLIT_DIR = Path("data/splits/feynman")

SEED = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


def create_splits():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    successful = []
    skipped = []
    failed = []

    datasets = sorted(
        path for path in RAW_DIR.iterdir()
        if path.is_dir() and (path / "data.npz").exists()
    )

    for dataset_dir in datasets:
        name = dataset_dir.name
        output_dir = SPLIT_DIR / name

        required_files = [
            "train.npz",
            "validation.npz",
            "test.npz",
            "split_indices.npz",
            "split_metadata.json",
        ]

        if output_dir.exists() and all(
            (output_dir / filename).exists()
            for filename in required_files
        ):
            skipped.append(name)
            print(f"[SKIP] {name}: existing complete splits")
            continue

        if output_dir.exists() and any(output_dir.iterdir()):
            failed.append((name, "Incomplete existing split directory"))
            print(f"[ERROR] {name}: directory is incomplete; untouched")
            continue

        try:
            data = np.load(dataset_dir / "data.npz")
            X = data["X"]
            y = data["y"]

            if len(X) != len(y):
                raise ValueError("X and y sample counts do not match")

            n = len(X)

            rng = np.random.default_rng(SEED)
            indices = rng.permutation(n)

            n_train = int(n * TRAIN_RATIO)
            n_validation = int(n * VALIDATION_RATIO)

            train_idx = indices[:n_train]
            validation_idx = indices[
                n_train:n_train + n_validation
            ]
            test_idx = indices[n_train + n_validation:]

            # Validate that all samples are assigned exactly once.
            combined = np.concatenate([
                train_idx, validation_idx, test_idx
            ])

            if len(np.unique(combined)) != n:
                raise ValueError("Duplicate or missing split indices")

            output_dir.mkdir(parents=True, exist_ok=True)

            splits = {
                "train": train_idx,
                "validation": validation_idx,
                "test": test_idx,
            }

            for split_name, idx in splits.items():
                np.savez_compressed(
                    output_dir / f"{split_name}.npz",
                    X=X[idx],
                    y=y[idx],
                )

            np.savez_compressed(
                output_dir / "split_indices.npz",
                **splits,
            )

            metadata = {
                "dataset_name": name,
                "split_method": "random permutation",
                "random_seed": SEED,
                "total_samples": n,
                "training_samples": len(train_idx),
                "validation_samples": len(validation_idx),
                "test_samples": len(test_idx),
                "training_ratio": TRAIN_RATIO,
                "validation_ratio": VALIDATION_RATIO,
                "test_ratio": TEST_RATIO,
            }

            with open(
                output_dir / "split_metadata.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(metadata, f, indent=4)

            successful.append(name)

            print(
                f"[OK] {name}: "
                f"train={len(train_idx)}, "
                f"validation={len(validation_idx)}, "
                f"test={len(test_idx)}"
            )

        except Exception as error:
            failed.append((name, str(error)))
            print(f"[ERROR] {name}: {error}")

    print("\n" + "=" * 55)
    print("SPLIT GENERATION SUMMARY")
    print("=" * 55)
    print("Total datasets:", len(datasets))
    print("Created:", len(successful))
    print("Skipped:", len(skipped))
    print("Failed:", len(failed))

    if failed:
        print("\nFailures:")
        for name, error in failed:
            print(name, ":", error)


if __name__ == "__main__":
    create_splits()
