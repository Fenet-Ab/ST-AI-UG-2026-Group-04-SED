
import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

REGISTRY_PATH = ROOT / "data/evaluation/feynman/ground_truth.json"

EQUATIONS_PATH = (
    ROOT / "data/raw/feyman/source/FeynmanEquations.csv"
)

UNITS_PATH = (
    ROOT / "data/raw/feyman/source/units.csv"
)

OUTPUT_PATH = (
    ROOT / "data/evaluation/feynman/variable_dimensions_preview.json"
)


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def clean(value):
    """Convert CSV values into clean strings or None."""
    if pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() == "nan":
        return None

    return value


def get_dimension(row):
    """
    Convert PhySO dimensions into seven SI dimensions.

    PhySO source dimensions:
        m  = length
        s  = time
        kg = mass
        T  = temperature
        V  = voltage

    Output order:
        (L, M, T, I, Theta, N, J)
    """

    m = float(row["m"])
    s = float(row["s"])
    kg = float(row["kg"])
    temperature = float(row["T"])
    voltage = float(row["V"])

    return [
        m + 2 * voltage,
        kg + voltage,
        s - 3 * voltage,
        -voltage,
        temperature,
        0,
        0,
    ]


# --------------------------------------------------
# Load data
# --------------------------------------------------

with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
    registry = json.load(f)

equations_df = pd.read_csv(EQUATIONS_PATH)
units_df = pd.read_csv(UNITS_PATH)


# --------------------------------------------------
# Build unit lookup
# --------------------------------------------------

required_unit_columns = [
    "Variable", "m", "s", "kg", "T", "V"
]

missing_columns = [
    column
    for column in required_unit_columns
    if column not in units_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in units.csv: {missing_columns}"
    )

# Verified corrections for known upstream PhySO units.csv errors.
# In I.43.16 (v = mu_drift * q * Volt / d), mu_drift is mobility (s/kg),
# matching `mob` (m=0, s=1, kg=-1) rather than units.csv's inverted kg/s.
DIMENSION_OVERRIDES = {
    "mu_drift": [0.0, -1.0, 1.0, 0.0, 0.0, 0, 0],
}

unit_lookup = {}

for _, row in units_df.iterrows():
    variable = clean(row["Variable"])

    if variable is None:
        continue

    if variable in unit_lookup:
        raise ValueError(
            f"Duplicate unit definition for variable: {variable}"
        )

    try:
        dimension = DIMENSION_OVERRIDES.get(variable, get_dimension(row))
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid dimension values for variable: {variable}"
        )

    unit_lookup[variable] = dimension


# --------------------------------------------------
# Build source equation lookup
# --------------------------------------------------

equation_lookup = {}

for _, row in equations_df.iterrows():
    equation_id = clean(row["Filename"])

    if equation_id is None:
        continue

    if equation_id in equation_lookup:
        raise ValueError(
            f"Duplicate source equation ID: {equation_id}"
        )

    equation_lookup[equation_id] = row


# --------------------------------------------------
# Build mappings
# --------------------------------------------------

dimension_map = {}

errors = []
metadata_warnings = []

for registry_id, registry_entry in registry.items():

    source_id = registry_entry.get(
        "source_equation_id",
        registry_id
    )

    if source_id not in equation_lookup:
        errors.append(
            f"{registry_id}: source equation {source_id} not found"
        )
        continue

    row = equation_lookup[source_id]

    output_variable = clean(row["Output"])

    input_variables = []

    for i in range(1, 11):
        column = f"v{i}_name"

        if column not in equations_df.columns:
            continue

        variable = clean(row[column])

        if variable is not None:
            input_variables.append(variable)

    if output_variable is None:
        errors.append(
            f"{registry_id}: missing output variable"
        )
        continue

    # Check all input and output variables have units.
    all_variables = input_variables + [output_variable]

    missing_variables = [
        variable
        for variable in all_variables
        if variable not in unit_lookup
    ]

    if missing_variables:
        errors.append(
            f"{registry_id}: missing unit definitions "
            f"{missing_variables}"
        )
        continue

    # Compare source count with actual named inputs.
    reported_count = row["# variables"]

    try:
        reported_count = int(float(reported_count))

        if reported_count != len(input_variables):
            metadata_warnings.append({
                "equation_id": registry_id,
                "reported_count": reported_count,
                "actual_count": len(input_variables),
                "input_variables": input_variables,
            })

    except (TypeError, ValueError):
        metadata_warnings.append({
            "equation_id": registry_id,
            "reported_count": str(reported_count),
            "actual_count": len(input_variables),
            "input_variables": input_variables,
        })

    # Build dimensions for each variable.
    input_dimensions = {
        variable: unit_lookup[variable]
        for variable in input_variables
    }

    output_dimension = unit_lookup[output_variable]

    dimension_map[registry_id] = {
        "source_equation_id": source_id,
        "input_variables": input_variables,
        "input_dimensions": input_dimensions,
        "output_variable": output_variable,
        "output_dimension": output_dimension,
        "dimension_order": [
            "L", "M", "T", "I", "Theta", "N", "J"
        ],
        "dimension_source": "PhySO Feynman units.csv",
    }


# --------------------------------------------------
# Validation summary
# --------------------------------------------------

print("=" * 65)
print("FEYNMAN DIMENSION MAPPING VALIDATION")
print("=" * 65)

print(f"Registry equations: {len(registry)}")
print(f"Source equation records: {len(equation_lookup)}")
print(f"Unit definitions: {len(unit_lookup)}")
print("-" * 65)

print(f"Successfully mapped: {len(dimension_map)}")
print(f"Errors: {len(errors)}")
print(f"Metadata warnings: {len(metadata_warnings)}")


if errors:
    print("\nERRORS")

    for error in errors:
        print("-", error)


if metadata_warnings:
    print("\nVARIABLE COUNT WARNINGS")

    for warning in metadata_warnings:
        print(
            f"{warning['equation_id']}: "
            f"reported={warning['reported_count']}, "
            f"actual={warning['actual_count']}"
        )


# --------------------------------------------------
# Save preview separately
# --------------------------------------------------

if not errors and len(dimension_map) == len(registry):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            dimension_map,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nPASS: All equations have dimension mappings.")
    print(f"Preview saved to: {OUTPUT_PATH}")

else:
    print("\nFAIL: Dimension mapping is incomplete.")
    print("Preview was not saved.")
    raise SystemExit(1)


# --------------------------------------------------
# Display example mappings
# --------------------------------------------------

print("\nEXAMPLE DIMENSION MAPPINGS")

for equation_id in [
    "I.12.1",
    "I.14.3",
    "I.15.10",
    "II.11.7",
    "II.37.1",
]:

    if equation_id not in dimension_map:
        continue

    entry = dimension_map[equation_id]

    print(f"\n{equation_id}")
    print("Inputs:", entry["input_variables"])

    for variable, dimension in entry["input_dimensions"].items():
        print(f"  {variable}: {dimension}")

    print(
        f"Output ({entry['output_variable']}): "
        f"{entry['output_dimension']}"
    )

print("\n" + "=" * 65)
