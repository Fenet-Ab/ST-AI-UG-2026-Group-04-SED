"""Random and structure-aware population initialization."""

import random

from ..expression import (
    ConstantNode,
    PiNode,
    VariableNode,
    OperatorNode,
    ExpressionTree,
)

BINARY_OPERATORS = ["+", "-", "*", "/", "^"]
UNARY_OPERATORS = ["square", "sin", "cos", "ln", "sqrt", "exp"]
INTEGER_POWER_EXPONENTS = [2, 3, 4]
INTEGER_POWER_PROBABILITY = 0.6


def generate_random_tree(
    n_variables,
    max_depth=3,
    current_depth=0,
    method="grow",
):
    if n_variables < 1:
        raise ValueError("At least one input variable is required.")

    if max_depth < 0:
        raise ValueError("max_depth cannot be negative.")

    if current_depth >= max_depth:
        return generate_terminal(n_variables)

    if method == "full":
        make_operator = True
    elif method == "grow":
        make_operator = random.random() < 0.7
    else:
        raise ValueError("method must be 'grow' or 'full'.")

    if not make_operator:
        return generate_terminal(n_variables)

    operator = random.choice(BINARY_OPERATORS + UNARY_OPERATORS)

    if operator in UNARY_OPERATORS:
        child = generate_random_tree(
            n_variables, max_depth, current_depth + 1, method
        )
        return ExpressionTree(OperatorNode(operator, [child.root]))

    left = generate_random_tree(
        n_variables, max_depth, current_depth + 1, method
    )

    if operator == "^" and random.random() < INTEGER_POWER_PROBABILITY:
        exponent = ConstantNode(random.choice(INTEGER_POWER_EXPONENTS))
        return ExpressionTree(
            OperatorNode("^", [left.root, exponent])
        )

    right = generate_random_tree(
        n_variables, max_depth, current_depth + 1, method
    )

    return ExpressionTree(
        OperatorNode(operator, [left.root, right.root])
    )


def generate_terminal(n_variables):
    """Generate a variable, numerical constant, or fixed pi terminal."""

    choice = random.random()

    if choice < 0.65:
        return ExpressionTree(
            VariableNode(random.randrange(n_variables))
        )

    if choice < 0.90:
        return ExpressionTree(
            ConstantNode(random.uniform(-5.0, 5.0))
        )

    return ExpressionTree(PiNode())


def generate_variable_product(n_variables):
    variables = list(range(n_variables))
    random.shuffle(variables)

    root = VariableNode(variables[0])

    for index in variables[1:]:
        root = OperatorNode("*", [root, VariableNode(index)])

    return ExpressionTree(root)


def generate_squared_variable_tree(n_variables):
    """Generate a product with one squared variable."""

    if n_variables < 2:
        raise ValueError("At least two variables are required.")

    variables = list(range(n_variables))
    squared_index = random.choice(variables)

    root = OperatorNode(
        "*",
        [
            ConstantNode(1.0),
            OperatorNode("square", [VariableNode(squared_index)]),
        ],
    )

    remaining = [
        index for index in variables if index != squared_index
    ]
    random.shuffle(remaining)

    for index in remaining:
        root = OperatorNode(
            "*",
            [root, VariableNode(index)],
        )

    return ExpressionTree(root)


def initialize_population(
    population_size,
    n_variables,
    max_depth=3,
):
    if population_size < 1:
        raise ValueError("population_size must be positive.")

    if n_variables < 1:
        raise ValueError("At least one input variable is required.")

    if max_depth < 0:
        raise ValueError("max_depth cannot be negative.")

    # Exact depth requirements of the structured seed templates:
    # - generate_squared_variable_tree(n) builds depth n + 1
    # - generate_variable_product(n) builds depth n - 1
    can_seed_squared = n_variables >= 2 and max_depth >= n_variables + 1
    can_seed_product = n_variables >= 2 and max_depth >= n_variables - 1

    population = []

    for i in range(population_size):
        if i % 5 == 0 and can_seed_squared:
            population.append(
                generate_squared_variable_tree(n_variables)
            )
        elif i % 5 == 1 and can_seed_product:
            population.append(
                generate_variable_product(n_variables)
            )
        else:
            method = "full" if i % 2 == 0 else "grow"
            population.append(
                generate_random_tree(
                    n_variables=n_variables,
                    max_depth=max_depth,
                    method=method,
                )
            )

    return population
