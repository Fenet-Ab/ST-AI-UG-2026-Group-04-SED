
import json
import pandas as pd

from sympy import sympify, simplify


# ============================================================
# CONFIGURATION
# ============================================================

REGISTRY_FILE = "data/evaluation/feynman/ground_truth.json"
EQUATIONS_FILE = "data/raw/feyman/source/FeynmanEquations.csv"
UNITS_FILE = "data/raw/feyman/source/units.csv"


# ============================================================
# LOAD DATA
# ============================================================

with open(REGISTRY_FILE, encoding="utf-8") as f:
    registry = json.load(f)

equations = pd.read_csv(EQUATIONS_FILE)
units = pd.read_csv(UNITS_FILE)


# Remove empty rows and rows without identifiers.
equations = equations.dropna(subset=["Filename"]).copy()
units = units.dropna(subset=["Variable"]).copy()

equations["Filename"] = equations["Filename"].astype(str).str.strip()
units["Variable"] = units["Variable"].astype(str).str.strip()

equations = equations[equations["Filename"] != ""].copy()
units = units[units["Variable"] != ""].copy()


# ============================================================
# CHECK DUPLICATE SOURCE IDS
# ============================================================

duplicates = equations.loc[
    equations["Filename"].duplicated(keep=False),
    "Filename"
].unique()

if len(duplicates):
    raise ValueError(
        f"Duplicate source IDs: {list(duplicates)}"
    )


equation_lookup = equations.set_index("Filename").to_dict("index")
unit_variables = set(units["Variable"])


# ============================================================
# VALIDATION RESULTS
# ============================================================

missing_equations = []
missing_variables = []
formula_mismatches = []
metadata_warnings = []

matched = 0


# ============================================================
# HELPER FUNCTIONS
# ============================================================


def formulas_equivalent(formula_a, formula_b):
    """
    Compare two mathematical expressions using SymPy.

    All variable names are explicitly converted to Symbols
    to avoid conflicts with SymPy's built-in functions.
    """

    try:
        import re
        from sympy import Symbol, sympify, simplify

        formula_a = str(formula_a).strip().replace("^", "**")
        formula_b = str(formula_b).strip().replace("^", "**")

        # Identify variable names in both expressions.
        identifiers = set(
            re.findall(r"\b[A-Za-z_]\w*\b", formula_a)
            + re.findall(r"\b[A-Za-z_]\w*\b", formula_b)
        )

        # Mathematical functions and constants used in Feynman.
        reserved = {
            "sqrt", "sin", "cos", "tan",
            "arcsin", "arccos", "arctan",
            "exp", "log", "ln", "tanh",
            "pi", "E"
        }

        # Explicitly define every other identifier as a Symbol.
        local_symbols = {
            name: Symbol(name)
            for name in identifiers
            if name not in reserved
        }

        expression_a = sympify(
            formula_a,
            locals=local_symbols
        )

        expression_b = sympify(
            formula_b,
            locals=local_symbols
        )

        return simplify(expression_a - expression_b) == 0

    except Exception as error:

        print(
            "\nFormula comparison error:",
            formula_a,
            "VS",
            formula_b,
            "| Error:",
            error
        )

        return False



def get_named_inputs(row):
    """
    Extract actual named input variables.

    Empty CSV fields are ignored.
    The reported '# variables' column is not trusted
    because some source records contain incorrect counts.
    """

    variables = []

    for i in range(1, 11):

        value = row.get(f"v{i}_name")

        if pd.notna(value) and str(value).strip():
            variables.append(str(value).strip())

    return variables


def get_registry_formula(item):
    """
    Extract the right-hand side of the registry equation.

    Example:
        F = mu*Nn

    Returns:
        mu*Nn
    """

    formula = item.get("original_equation", "")

    if "=" in formula:
        formula = formula.split("=", 1)[1]

    return formula.strip()


# ============================================================
# MAIN VALIDATION
# ============================================================

for equation_id, item in sorted(registry.items()):

    # Use PhySO source ID when the registry has an explicit mapping.
    # Otherwise, use the original registry ID.
    source_id = item.get("source_equation_id", equation_id)

    # --------------------------------------------------------
    # 1. CHECK EQUATION MATCHING
    # --------------------------------------------------------

    if source_id not in equation_lookup:

        missing_equations.append(
            (equation_id, source_id)
        )

        continue

    row = equation_lookup[source_id]
    matched += 1

    # --------------------------------------------------------
    # 2. CHECK MATHEMATICAL FORMULA EQUIVALENCE
    # --------------------------------------------------------

    registry_formula = get_registry_formula(item)
    source_formula = str(row.get("Formula", "")).strip()

    if not formulas_equivalent(
        registry_formula,
        source_formula
    ):

        formula_mismatches.append(
            (
                equation_id,
                source_id,
                registry_formula,
                source_formula
            )
        )

    # --------------------------------------------------------
    # 3. EXTRACT INPUT AND OUTPUT VARIABLES
    # --------------------------------------------------------

    input_variables = get_named_inputs(row)

    output_variable = str(row["Output"]).strip()

    # --------------------------------------------------------
    # 4. CHECK SOURCE VARIABLE COUNT
    # --------------------------------------------------------

    reported_count = int(row["# variables"])

    actual_count = len(input_variables)

    if reported_count != actual_count:

        metadata_warnings.append(
            (
                equation_id,
                source_id,
                reported_count,
                actual_count,
                input_variables
            )
        )

    # --------------------------------------------------------
    # 5. CHECK UNIT DEFINITIONS
    # --------------------------------------------------------

    all_variables = input_variables + [output_variable]

    for variable in all_variables:

        if variable not in unit_variables:

            missing_variables.append(
                (
                    equation_id,
                    source_id,
                    variable
                )
            )


# ============================================================
# PRINT VALIDATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("FEYNMAN SOURCE VALIDATION")
print("=" * 70)

print("Registry equations:", len(registry))
print("Source equation rows:", len(equations))
print("Source unit definitions:", len(units))

print("-" * 70)

print("Matched equations:", matched)
print("Missing equations:", len(missing_equations))
print("Formula mismatches:", len(formula_mismatches))
print("Missing variable definitions:", len(missing_variables))
print("Source metadata warnings:", len(metadata_warnings))


# ============================================================
# REPORT MISSING EQUATIONS
# ============================================================

if missing_equations:

    print("\nMISSING EQUATIONS")

    for registry_id, source_id in missing_equations:

        print(
            f"{registry_id} -> {source_id}"
        )


# ============================================================
# REPORT FORMULA MISMATCHES
# ============================================================

if formula_mismatches:

    print("\nFORMULA MISMATCHES")

    for (
        registry_id,
        source_id,
        registry_formula,
        source_formula
    ) in formula_mismatches:

        print(f"\n{registry_id} -> {source_id}")

        print("Registry:", registry_formula)
        print("Source:  ", source_formula)


# ============================================================
# REPORT MISSING UNIT DEFINITIONS
# ============================================================

if missing_variables:

    print("\nVARIABLES WITHOUT UNIT DEFINITIONS")

    for registry_id, source_id, variable in missing_variables:

        print(
            f"{registry_id} -> {source_id} -> {variable}"
        )


# ============================================================
# REPORT SOURCE METADATA WARNINGS
# ============================================================

if metadata_warnings:

    print("\nSOURCE VARIABLE-COUNT WARNINGS")

    for (
        registry_id,
        source_id,
        reported_count,
        actual_count,
        variables
    ) in metadata_warnings:

        print(f"\nEquation: {registry_id} -> {source_id}")

        print("Reported count:", reported_count)
        print("Actual named inputs:", actual_count)
        print("Named variables:", variables)


# ============================================================
# EXAMPLE VARIABLE MAPPINGS
# ============================================================

print("\n" + "=" * 70)
print("EXAMPLE VARIABLE MAPPINGS")
print("=" * 70)

example_ids = [
    "I.12.1",
    "I.14.3",
    "I.10.7",
    "I.11.19",
    "I.15.10",
    "I.48.20",
    "II.11.7",
    "II.37.1"
]

for equation_id in example_ids:

    if equation_id not in registry:
        continue

    item = registry[equation_id]

    source_id = item.get(
        "source_equation_id",
        equation_id
    )

    if source_id not in equation_lookup:
        continue

    row = equation_lookup[source_id]

    print(
        f"\n{equation_id} -> {source_id}"
    )

    print("Output:", row["Output"])

    print(
        "Inputs:",
        get_named_inputs(row)
    )

    print("Formula:", row["Formula"])


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70)

if (
    matched == len(registry)
    and not missing_equations
    and not formula_mismatches
    and not missing_variables
):

    print("PASS: All registry equations matched their source records.")
    print("PASS: All formulas are mathematically equivalent.")
    print("PASS: All variables have unit definitions.")

else:

    print("VALIDATION NEEDS ATTENTION.")

if metadata_warnings:

    print(
        f"WARNING: {len(metadata_warnings)} source records "
        "have inconsistent variable counts."
    )

print("=" * 70)
