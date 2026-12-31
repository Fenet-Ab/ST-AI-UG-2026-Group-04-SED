"""Recompute size, depth and unit columns from the stored expressions.

Runs recorded before 2026-12-23 23:00 have two measurement errors in these
columns. The printer wrote (A)^2 ^ B for (A^2)^B, which reads back as A^(2^B),
and squaring was counted as one node or two depending on the spelling.
Predictions, errors and recovery never used the text and are unaffected.
The original file is kept once as baseline_results.original.csv.
"""

import re
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.baselines.runner import _structure_metrics
from src.vrc_gp.data_loader import load_units

NEGATIVE_BASE = re.compile(r"\((-[0-9.]+(?:e[-+]?\d+)?) \^ ")


def bracket_squared_bases(text):
    """Rewrite every '(A)^2 ^ ' as '((A)^2) ^ '."""
    position = text.find(")^2 ^ ")
    while position != -1:
        level, start = 0, position
        while True:
            level += {")": 1, "(": -1}.get(text[start], 0)
            if level == 0:
                break
            start -= 1
        end = position + len(")^2")
        text = f"{text[:start]}({text[start:end]}){text[end:]}"
        position = text.find(")^2 ^ ")
    return text


def main():
    for name in sys.argv[1:]:
        path = Path(name)
        backup = path.with_name("baseline_results.original.csv")
        if not backup.exists():
            shutil.copy2(path, backup)

        runs = pd.read_csv(path)
        for column in ("unit_consistent", "matches_target_unit"):
            runs[column] = runs[column].astype(object)
        changed = {}
        for index, row in runs[runs["status"] == "success"].iterrows():
            text = NEGATIVE_BASE.sub(
                r"((\1) ^ ", bracket_squared_bases(str(row["expression"]))
            )
            runs.at[index, "expression"] = text
            metrics = _structure_metrics(
                text, *load_units(row["equation"], row["benchmark"])
            )
            for column, value in metrics.items():
                if str(row[column]) != str(value) and value is not None:
                    if float(row[column]) != float(value):
                        changed[column] = changed.get(column, 0) + 1
                    runs.at[index, column] = value
        runs.to_csv(path, index=False)
        print(f"{path}: changed {changed}")


if __name__ == "__main__":
    main()
