
import json
from pathlib import Path


OUTPUT_DIR = Path("data/evaluation/nguyen")
OUTPUT_FILE = OUTPUT_DIR / "ground_truth.json"

RAW_DIR = Path("data/raw/nguyen")


# Tokens use X_0 and X_1 to match the VRC-GP variable convention.
GROUND_TRUTH = {
    "Nguyen-1": {
        "original_equation": "x^3 + x^2 + x",
        "ground_truth_tokens": [
            "X_0", "^", "3", "+",
            "X_0", "^", "2", "+", "X_0",
        ],
        "number_of_variables": 1,
    },
    "Nguyen-2": {
        "original_equation": "x^4 + x^3 + x^2 + x",
        "ground_truth_tokens": [
            "X_0", "^", "4", "+",
            "X_0", "^", "3", "+",
            "X_0", "^", "2", "+", "X_0",
        ],
        "number_of_variables": 1,
    },
    "Nguyen-3": {
        "original_equation": "x^5 + x^4 + x^3 + x^2 + x",
        "ground_truth_tokens": [
            "X_0", "^", "5", "+",
            "X_0", "^", "4", "+",
            "X_0", "^", "3", "+",
            "X_0", "^", "2", "+", "X_0",
        ],
        "number_of_variables": 1,
    },
    "Nguyen-4": {
        "original_equation": "x^6 + x^5 + x^4 + x^3 + x^2 + x",
        "ground_truth_tokens": [
            "X_0", "^", "6", "+",
            "X_0", "^", "5", "+",
            "X_0", "^", "4", "+",
            "X_0", "^", "3", "+",
            "X_0", "^", "2", "+", "X_0",
        ],
        "number_of_variables": 1,
    },
    "Nguyen-5": {
        "original_equation": "sin(x^2) * cos(x) - 1",
        "ground_truth_tokens": [
            "sin", "(", "X_0", "^", "2", ")",
            "*",
            "cos", "(", "X_0", ")",
            "-", "1",
        ],
        "number_of_variables": 1,
    },
    "Nguyen-6": {
        "original_equation": "sin(x) + sin(x + x^2)",
        "ground_truth_tokens": [
            "sin", "(", "X_0", ")",
            "+",
            "sin", "(", "X_0", "+", "X_0", "^", "2", ")",
        ],
        "number_of_variables": 1,
    },
    "Nguyen-7": {
        "original_equation": "ln(x + 1) + ln(x^2 + 1)",
        "ground_truth_tokens": [
            "ln", "(", "X_0", "+", "1", ")",
            "+",
            "ln", "(", "X_0", "^", "2", "+", "1", ")",
        ],
        "number_of_variables": 1,
    },
    "Nguyen-8": {
        "original_equation": "sqrt(x)",
        "ground_truth_tokens": [
            "sqrt", "(", "X_0", ")",
        ],
        "number_of_variables": 1,
    },
    "Nguyen-9": {
        "original_equation": "sin(x) + sin(y^2)",
        "ground_truth_tokens": [
            "sin", "(", "X_0", ")",
            "+",
            "sin", "(", "X_1", "^", "2", ")",
        ],
        "number_of_variables": 2,
    },
    "Nguyen-10": {
        "original_equation": "2 * sin(x) * cos(y)",
        "ground_truth_tokens": [
            "2", "*",
            "sin", "(", "X_0", ")",
            "*",
            "cos", "(", "X_1", ")",
        ],
        "number_of_variables": 2,
    },
    "Nguyen-11": {
        "original_equation": "x^y",
        "ground_truth_tokens": [
            "X_0", "^", "X_1",
        ],
        "number_of_variables": 2,
    },
    "Nguyen-12": {
        "original_equation": "x^4 - x^3 + 0.5*y^2 - y",
        "ground_truth_tokens": [
            "X_0", "^", "4",
            "-", "X_0", "^", "3",
            "+", "0.5", "*",
            "X_1", "^", "2",
            "-", "X_1",
        ],
        "number_of_variables": 2,
    },
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "Inspect it before deciding whether to replace it."
        )

    # Check that all 12 raw datasets exist before writing ground truth.
    for name in GROUND_TRUTH:
        if not (RAW_DIR / name / "data.npz").exists():
            raise FileNotFoundError(
                f"Missing raw dataset: {RAW_DIR / name / 'data.npz'}"
            )

    result = {}

    for name, equation in GROUND_TRUTH.items():
        result[name] = {
            **equation,
            "source": "Nguyen 12-problem benchmark suite",
            "source_version": "1.0.0",
            "seed": 42,
        }

    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    try:
        with temp_file.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

        temp_file.replace(OUTPUT_FILE)

    finally:
        temp_file.unlink(missing_ok=True)

    print(f"Created: {OUTPUT_FILE}")
    print(f"Number of equations: {len(result)}")


if __name__ == "__main__":
    main()
