"""The operator set shared by every compared method.

VRC-GP, Standard GP and Parsimony GP use + - * / ^ square sin cos ln sqrt exp
(see gp/initialization.py). External tools must search the same space, so each
adapter takes its operator names from this table.
"""

PYSR_BINARY = ("+", "-", "*", "/", "^")
PYSR_UNARY = ("square", "sin", "cos", "log", "sqrt", "exp")

OPERON_SYMBOLS = (
    "add", "sub", "mul", "div", "pow",
    "square", "sin", "cos", "log", "sqrt", "exp",
    "constant", "variable",
)

GPLEARN_BUILTIN = ("add", "sub", "mul", "div", "sin", "cos", "log", "sqrt")

# uDSR has no general power operator. It has the powers 2 to 4 instead.
UDSR_FUNCTIONS = (
    "add", "sub", "mul", "div", "n2", "n3", "n4",
    "sin", "cos", "log", "sqrt", "exp", "poly",
)
