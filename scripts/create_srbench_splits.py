"""Download the SRBench black-box regression problems and split them.

SRBench's black-box track uses the PMLB regression data sets that are not
synthetic physics problems (names starting with feynman_ or strogatz_). As in
SRBench, at most 10,000 rows are used, and inputs and target are standardized
with statistics of the training split.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.data_loader import DATA_DIRS

SEED = 42
MAX_ROWS = 10_000
MIN_ROWS = 40
GROUND_TRUTH_PREFIXES = ("feynman_", "strogatz_")
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "pmlb"


def standardize(train, *others):
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return [(part - mean) / std for part in (train, *others)]


def create_split(name):
    from pmlb import fetch_data

    folder = DATA_DIRS["srbench"] / name
    if (folder / "split_metadata.json").is_file():
        return "exists"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    X, y = fetch_data(name, return_X_y=True, local_cache_dir=str(CACHE_DIR))
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float).reshape(-1)

    finite = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[finite], y[finite]
    if len(y) < MIN_ROWS:
        return f"skipped ({len(y)} rows)"

    order = np.random.default_rng(SEED).permutation(len(y))[:MAX_ROWS]
    n_train, n_validation = int(0.70 * len(order)), int(0.15 * len(order))
    parts = np.split(order, [n_train, n_train + n_validation])

    X_parts = standardize(*(X[index] for index in parts))
    y_parts = standardize(*(y[index] for index in parts))

    folder.mkdir(parents=True, exist_ok=True)
    for split, X_part, y_part in zip(
        ("train", "validation", "test"), X_parts, y_parts
    ):
        np.savez_compressed(folder / f"{split}.npz", X=X_part, y=y_part)

    (folder / "split_metadata.json").write_text(json.dumps({
        "source": "PMLB",
        "random_seed": SEED,
        "rows_available": int(finite.sum()),
        "rows_used": len(order),
        "features": int(X.shape[1]),
        "standardized_with": "training split",
    }, indent=2), encoding="utf-8")
    return "created"


def main():
    from pmlb import regression_dataset_names

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=None)
    args = parser.parse_args()

    names = args.datasets or [
        name for name in regression_dataset_names
        if not name.startswith(GROUND_TRUTH_PREFIXES)
    ]
    print(f"{len(names)} data sets")
    for name in names:
        try:
            print(f"{name}: {create_split(name)}", flush=True)
        except Exception as exc:
            print(f"{name}: FAILED {exc!r}", flush=True)


if __name__ == "__main__":
    main()
