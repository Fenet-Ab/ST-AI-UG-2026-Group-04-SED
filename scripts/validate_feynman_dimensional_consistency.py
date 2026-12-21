
import json
import math
import re
from pathlib import Path


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

REGISTRY_PATH = (
    ROOT / "data/evaluation/feynman/ground_truth.json"
)

DIMENSION_MAP_PATH = (
    ROOT / "data/evaluation/feynman/variable_dimensions_preview.json"
)

REPORT_PATH = (
    ROOT / "data/evaluation/feynman/dimensional_validation_report.json"
)

DIMENSION_SIZE = 7
TOLERANCE = 1e-9

FUNCTIONS = {
    "sqrt", "sin", "cos", "tan",
    "arcsin", "arccos", "arctan",
    "exp", "ln", "tanh"
}

DIMENSIONLESS = [0.0] * DIMENSION_SIZE


# --------------------------------------------------
# Dimension operations
# --------------------------------------------------

def add_dimensions(a, b):
    return [x + y for x, y in zip(a, b)]


def subtract_dimensions(a, b):
    return [x - y for x, y in zip(a, b)]


def scale_dimension(a, factor):
    return [x * factor for x in a]


def is_dimensionless(dimension):
    return all(abs(x) < TOLERANCE for x in dimension)


def dimensions_equal(a, b):
    return all(
        abs(x - y) < TOLERANCE
        for x, y in zip(a, b)
    )


def format_dimension(dimension):
    names = ["L", "M", "T", "I", "Theta", "N", "J"]

    parts = []

    for name, exponent in zip(names, dimension):
        if abs(exponent) > TOLERANCE:
            parts.append(f"{name}^{exponent:g}")

    return "dimensionless" if not parts else " ".join(parts)


# --------------------------------------------------
# Recursive-descent dimensional parser
# --------------------------------------------------

class DimensionalParser:

    def __init__(self, tokens, input_dimensions):
        self.tokens = tokens
        self.input_dimensions = input_dimensions
        self.position = 0

    def current(self):
        if self.position >= len(self.tokens):
            return None

        return self.tokens[self.position]

    def consume(self):
        token = self.current()

        if token is None:
            raise ValueError("Unexpected end of expression")

        self.position += 1
        return token

    def expect(self, expected):
        actual = self.consume()

        if actual != expected:
            raise ValueError(
                f"Expected {expected!r}, got {actual!r}"
            )

    def parse(self):
        dimension = self.parse_expression()

        if self.position != len(self.tokens):
            raise ValueError(
                f"Unexpected token {self.current()!r} "
                f"at position {self.position}"
            )

        return dimension

    # expression = term (('+' | '-') term)*

    def parse_expression(self):
        dimension = self.parse_term()

        while self.current() in {"+", "-"}:

            operator = self.consume()
            right = self.parse_term()

            if not dimensions_equal(dimension, right):
                raise ValueError(
                    f"Dimensional mismatch at '{operator}': "
                    f"{format_dimension(dimension)} versus "
                    f"{format_dimension(right)}"
                )

            dimension = dimension

        return dimension

    # term = unary (('*' | '/') unary)*

    def parse_term(self):
        dimension = self.parse_unary()

        while self.current() in {"*", "/"}:

            operator = self.consume()
            right = self.parse_unary()

            if operator == "*":
                dimension = add_dimensions(
                    dimension, right
                )
            else:
                dimension = subtract_dimensions(
                    dimension, right
                )

        return dimension

    # unary = 'u-' unary | power

    def parse_unary(self):
        if self.current() == "u-":
            self.consume()

            # Negation does not change dimensions.
            return self.parse_unary()

        return self.parse_power()

    # power = primary ('^2' | '^3')*

    def parse_power(self):
        dimension = self.parse_primary()

        while self.current() in {"^2", "^3"}:

            exponent_token = self.consume()
            exponent = int(exponent_token[1:])

            dimension = scale_dimension(
                dimension, exponent
            )

        return dimension

    # primary = variable | number | pi | '(' expression ')'
    #         | function '(' expression ')'

    def parse_primary(self):
        token = self.current()

        if token is None:
            raise ValueError("Unexpected end of expression")

        # Parenthesized expression
        if token == "(":
            self.consume()

            dimension = self.parse_expression()

            self.expect(")")

            return dimension

        # Mathematical functions
        if token in FUNCTIONS:
            function = self.consume()

            self.expect("(")

            argument_dimension = self.parse_expression()

            self.expect(")")

            if function == "sqrt":
                return scale_dimension(
                    argument_dimension, 0.5
                )

            if not is_dimensionless(argument_dimension):
                raise ValueError(
                    f"Function '{function}' requires a "
                    f"dimensionless argument, but received "
                    f"{format_dimension(argument_dimension)}"
                )

            return DIMENSIONLESS.copy()

        # Indexed physical variables
        match = re.fullmatch(r"X_(\d+)", token)

        if match:
            self.consume()

            index = int(match.group(1))

            if index >= len(self.input_dimensions):
                raise ValueError(
                    f"Variable {token} has no corresponding "
                    f"input dimension. Available inputs: "
                    f"{len(self.input_dimensions)}"
                )

            return self.input_dimensions[index]

        # Dimensionless mathematical constant
        if token == "pi":
            self.consume()
            return DIMENSIONLESS.copy()

        # Numeric constants
        try:
            float(token)
            self.consume()
            return DIMENSIONLESS.copy()

        except ValueError:
            raise ValueError(
                f"Unsupported token {token!r} "
                f"at position {self.position}"
            )


# --------------------------------------------------
# Load source data
# --------------------------------------------------

with open(REGISTRY_PATH, encoding="utf-8") as f:
    registry = json.load(f)

with open(DIMENSION_MAP_PATH, encoding="utf-8") as f:
    dimension_map = json.load(f)


# --------------------------------------------------
# Validate equations
# --------------------------------------------------

valid_equations = []
invalid_equations = []
unsupported_equations = []

for equation_id, entry in registry.items():

    try:
        mapping = dimension_map[equation_id]

        tokens = entry["ground_truth_tokens"]

        input_variables = mapping["input_variables"]

        input_dimension_dict = mapping["input_dimensions"]

        output_dimension = mapping["output_dimension"]

        # Preserve source input order when creating X_i mapping.
        input_dimensions = [
            input_dimension_dict[variable]
            for variable in input_variables
        ]

        parser = DimensionalParser(
            tokens=tokens,
            input_dimensions=input_dimensions
        )

        calculated_dimension = parser.parse()

        if dimensions_equal(
            calculated_dimension,
            output_dimension
        ):

            valid_equations.append({
                "equation_id": equation_id,
                "status": "valid",
                "calculated_dimension": calculated_dimension,
                "expected_dimension": output_dimension,
            })

        else:

            invalid_equations.append({
                "equation_id": equation_id,
                "reason": "Output dimension mismatch",
                "calculated_dimension": calculated_dimension,
                "expected_dimension": output_dimension,
                "calculated_readable": format_dimension(
                    calculated_dimension
                ),
                "expected_readable": format_dimension(
                    output_dimension
                ),
            })

    except KeyError as error:

        unsupported_equations.append({
            "equation_id": equation_id,
            "reason": f"Missing metadata: {error}",
        })

    except (ValueError, IndexError, ZeroDivisionError) as error:

        # Parser errors include both dimensional violations
        # and unsupported expression structures.
        message = str(error)

        if (
            "Dimensional mismatch" in message
            or "dimensionless argument" in message
        ):

            invalid_equations.append({
                "equation_id": equation_id,
                "reason": message,
            })

        else:

            unsupported_equations.append({
                "equation_id": equation_id,
                "reason": message,
            })


# --------------------------------------------------
# Generate report
# --------------------------------------------------

report = {
    "total_equations": len(registry),
    "valid_count": len(valid_equations),
    "invalid_count": len(invalid_equations),
    "unsupported_count": len(unsupported_equations),
    "valid_equations": valid_equations,
    "invalid_equations": invalid_equations,
    "unsupported_equations": unsupported_equations,
}

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(
        report,
        f,
        indent=4,
        ensure_ascii=False
    )


# --------------------------------------------------
# Display summary
# --------------------------------------------------

print("=" * 65)
print("FEYNMAN DIMENSIONAL CONSISTENCY VALIDATION")
print("=" * 65)

print(f"Total equations:      {len(registry)}")
print(f"Dimensionally valid:  {len(valid_equations)}")
print(f"Dimensionally invalid:{len(invalid_equations)}")
print(f"Unsupported:          {len(unsupported_equations)}")

print("\n" + "-" * 65)

if invalid_equations:
    print("DIMENSIONAL VIOLATIONS")

    for item in invalid_equations:
        print(f"\n{item['equation_id']}")
        print("Reason:", item["reason"])

        if "calculated_readable" in item:
            print("Calculated:", item["calculated_readable"])
            print("Expected:  ", item["expected_readable"])

if unsupported_equations:
    print("\nUNSUPPORTED OR UNRESOLVED EXPRESSIONS")

    for item in unsupported_equations:
        print(f"\n{item['equation_id']}")
        print("Reason:", item["reason"])

print("\n" + "-" * 65)
print("REPORT SAVED TO:")
print(REPORT_PATH)

print("=" * 65)
