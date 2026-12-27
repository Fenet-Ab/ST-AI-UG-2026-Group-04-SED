
import json
from pathlib import Path


GROUND_TRUTH_FILE = Path(
    "data/evaluation/nguyen/ground_truth.json"
)

OUTPUT_FILE = Path(
    "data/evaluation/nguyen/variable_dimensions_preview.json"
)

DIMENSION_ORDER = ["L", "M", "T", "I", "Theta", "N", "J"]

DIMENSIONLESS = [0, 0, 0, 0, 0, 0, 0]

DIMENSION_SOURCE = (
    "Declared benchmark convention: all mathematical inputs "
    "and outputs are dimensionless."
)


def main():
    if not GROUND_TRUTH_FILE.exists():
        raise FileNotFoundError(GROUND_TRUTH_FILE)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "Inspect it before replacing."
        )

    with GROUND_TRUTH_FILE.open(encoding="utf-8") as file:
        ground_truth = json.load(file)

    dimension_map = {}

    for problem_name, equation in ground_truth.items():
        number_of_variables = equation["number_of_variables"]

        input_variables = [
            f"X_{i}" for i in range(number_of_variables)
        ]

        dimension_map[problem_name] = {
            "source_equation_id": problem_name,
            "input_variables": input_variables,
            "input_dimensions": {
                variable: DIMENSIONLESS.copy()
                for variable in input_variables
            },
            "output_variable": "y",
            "output_dimension": DIMENSIONLESS.copy(),
            "dimension_order": DIMENSION_ORDER,
            "dimension_source": DIMENSION_SOURCE,
        }

    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    try:
        with temp_file.open("w", encoding="utf-8") as file:
            json.dump(dimension_map, file, indent=4)

        temp_file.replace(OUTPUT_FILE)

    finally:
        temp_file.unlink(missing_ok=True)

    print(f"Created: {OUTPUT_FILE}")
    print(f"Problems mapped: {len(dimension_map)}")


if __name__ == "__main__":
    main()
