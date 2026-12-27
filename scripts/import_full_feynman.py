
import json
from pathlib import Path

import numpy as np
from SRToolkit.dataset import Feynman


RAW_DIR = Path("data/raw/feyman")
N_SAMPLES = 10_000
SEED = 42


def import_feynman_datasets():
    benchmark = Feynman()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    available = sorted(benchmark.list_datasets(verbose=False))

    successful = []
    skipped = []
    failed = []

    print(f"Available Feynman equations: {len(available)}")
    print(f"Importing into: {RAW_DIR.resolve()}")
    print("-" * 60)

    for index, name in enumerate(available, start=1):
        dataset_dir = RAW_DIR / name

        npz_path = dataset_dir / "data.npz"
        metadata_path = dataset_dir / "metadata.json"

        # Preserve datasets that are already complete.
        if npz_path.exists() and metadata_path.exists():
            skipped.append(name)
            print(f"[SKIP] {name}: already exists")
            continue

        # Do not overwrite an incomplete existing directory.
        if dataset_dir.exists() and any(dataset_dir.iterdir()):
            failed.append((name, "Existing directory is incomplete"))
            print(f"[ERROR] {name}: incomplete directory; left untouched")
            continue

        try:
            dataset = benchmark.create_dataset(
                name,
                n_samples=N_SAMPLES,
                seed=SEED,
            )

            X = np.asarray(dataset.X, dtype=np.float64)
            y = np.asarray(dataset.y, dtype=np.float64).reshape(-1)

            if X.ndim != 2 or len(X) != len(y):
                raise ValueError(
                    f"Invalid shapes: X={X.shape}, y={y.shape}"
                )

            if not np.isfinite(X).all() or not np.isfinite(y).all():
                raise ValueError("Dataset contains NaN or Inf values")

            metadata = {
                "dataset_name": name,
                "benchmark": "Feynman",
                "benchmark_version": benchmark.version,
                "source": "SRToolkit",
                "source_version": "1.6.0",
                "n_samples": int(X.shape[0]),
                "n_features": int(X.shape[1]),
                "X_shape": list(X.shape),
                "y_shape": list(y.shape),
                "seed": SEED,
                "ground_truth": dataset.ground_truth,
                "original_equation": dataset.original_equation,
                "contains_constants": bool(dataset.contains_constants),
                "dataset_metadata": dataset.dataset_metadata,
            }

            dataset_dir.mkdir(parents=True, exist_ok=True)

            # Write temporary files first.
            temp_npz = dataset_dir / "data.tmp.npz"
            temp_json = dataset_dir / "metadata.tmp.json"

            with open(temp_npz, "wb") as f:
                np.savez_compressed(f, X=X, y=y)

            with open(temp_json, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=4, ensure_ascii=False)

            # Move completed files into their final names.
            temp_npz.replace(npz_path)
            temp_json.replace(metadata_path)

            successful.append(name)

            print(
                f"[OK] {index}/{len(available)} {name} "
                f"X={X.shape}, y={y.shape}"
            )

        except Exception as error:
            failed.append((name, str(error)))
            print(f"[ERROR] {name}: {error}")

    print("\n" + "=" * 60)
    print("IMPORT SUMMARY")
    print("=" * 60)
    print("Available:", len(available))
    print("Imported:", len(successful))
    print("Skipped:", len(skipped))
    print("Failed:", len(failed))

    if failed:
        print("\nFailed datasets:")
        for name, error in failed:
            print(f" - {name}: {error}")

    print("\nTotal dataset directories:", len([
        p for p in RAW_DIR.iterdir() if p.is_dir()
    ]))


if __name__ == "__main__":
    import_feynman_datasets()
