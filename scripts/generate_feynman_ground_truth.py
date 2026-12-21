
import json
import re
import shutil
from pathlib import Path

from SRToolkit.dataset import Feynman


RAW_DIR = Path("data/raw/feyman")
OUTPUT_FILE = Path("data/evaluation/feynman/ground_truth.json")
BACKUP_FILE = Path(
    "data/evaluation/feynman/ground_truth_six_backup.json"
)


def generate_ground_truth():
    benchmark = Feynman(n_samples=10000, seed=42)

    available = sorted(benchmark.list_datasets(verbose=False))

    print("Available equations:", len(available))

    if len(available) != 100:
        raise RuntimeError(
            f"Expected 100 equations, found {len(available)}"
        )

    # Verify that every raw dataset is already present.
    missing_raw = [
        name for name in available
        if not (RAW_DIR / name / "data.npz").exists()
    ]

    if missing_raw:
        raise RuntimeError(
            f"Missing raw datasets: {missing_raw}"
        )

    # Preserve the current six-equation ground truth.
    if OUTPUT_FILE.exists() and not BACKUP_FILE.exists():
        shutil.copy2(OUTPUT_FILE, BACKUP_FILE)
        print("Original ground truth backed up:", BACKUP_FILE)

    registry = {}

    for index, name in enumerate(available, start=1):
        dataset = benchmark.create_dataset(name)

        tokens = [str(token) for token in dataset.ground_truth]

        if not tokens:
            raise ValueError(f"{name}: empty ground-truth expression")

        # Identify variables such as X_0, X_1, ..., X_8.
        variable_indices = sorted({
            int(index)
            for index in re.findall(r"X_(\d+)", " ".join(tokens))
        })

        number_of_variables = (
            max(variable_indices) + 1 if variable_indices else 0
        )

        # Ensure variable indices are continuous.
        expected_indices = list(range(number_of_variables))

        if variable_indices != expected_indices:
            raise ValueError(
                f"{name}: unexpected variable indices "
                f"{variable_indices}"
            )

        registry[name] = {
            "original_equation": str(dataset.original_equation),
            "ground_truth_tokens": tokens,
            "number_of_variables": number_of_variables,
            "source": "SRToolkit Feynman benchmark",
            "source_version": str(dataset.version),
            "seed": 42
        }

        print(
            f"[{index:03d}/100] {name}: "
            f"{number_of_variables} variables"
        )

    # Final checks before writing.
    if len(registry) != 100:
        raise RuntimeError(
            f"Expected 100 registry entries, got {len(registry)}"
        )

    if len(set(registry.keys())) != 100:
        raise RuntimeError("Duplicate equation IDs detected")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=4, ensure_ascii=False)

    # Atomic replacement after successful generation.
    temporary_file.replace(OUTPUT_FILE)

    print("\n" + "=" * 55)
    print("GROUND-TRUTH GENERATION COMPLETE")
    print("=" * 55)
    print("Total equations:", len(registry))
    print("Output:", OUTPUT_FILE)
    print("Backup:", BACKUP_FILE)


if __name__ == "__main__":
    generate_ground_truth()
