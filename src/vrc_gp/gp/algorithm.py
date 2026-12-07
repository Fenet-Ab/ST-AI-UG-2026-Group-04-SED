
"""Genetic programming algorithm for symbolic equation discovery."""

import random
import numpy as np

from .initialization import initialize_population
from .selection import tournament_selection
from .operators import mutate, crossover
from .fitness import calculate_rmse, calculate_fitness
from .constant_optimization import optimize_constants
from ..expression.repair import repair_expression


def genetic_programming(
    X,
    y,
    population_size=50,
    generations=30,
    max_depth=3,
    use_repair=True,
    crossover_rate=0.8,
    mutation_rate=0.2,
    tournament_size=3,
    random_seed=42,
    complexity_weight=0.01,
    constant_optimization_rate=0.2,
    constant_optimization_iterations=50,
):
    """Evolve expression trees using repair, complexity-aware fitness,
    and numerical constant optimization.

    Returns:
        best_tree: Best expression tree found.
        best_rmse: RMSE of the best expression.
        history: Best RMSE at each generation.
    """

    if not isinstance(use_repair, bool):
        raise ValueError("use_repair must be True or False.")

    if population_size < 2:
        raise ValueError("population_size must be at least 2.")

    if generations < 1:
        raise ValueError("generations must be at least 1.")

    if max_depth < 0:
        raise ValueError("max_depth cannot be negative.")

    if not 0 <= crossover_rate <= 1:
        raise ValueError("crossover_rate must be between 0 and 1.")

    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")

    if not 0 <= constant_optimization_rate <= 1:
        raise ValueError(
            "constant_optimization_rate must be between 0 and 1."
        )

    if tournament_size < 1:
        raise ValueError("tournament_size must be at least 1.")

    if constant_optimization_iterations < 1:
        raise ValueError(
            "constant_optimization_iterations must be at least 1."
        )

    if not np.isfinite(complexity_weight) or complexity_weight < 0:
        raise ValueError(
            "complexity_weight must be non-negative and finite."
        )

    random.seed(random_seed)
    np.random.seed(random_seed)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("X and y have incompatible shapes.")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must contain samples and features.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must contain finite values.")

    # Track how frequently the repair mechanism is used.
    repair_stats = {
        "total_calls": 0,
        "changed_expressions": 0,
        "total_repairs": 0,
        "repair_types": {},
    }

    def maybe_repair(tree):
        """Repair an expression and record repair activity."""

        if not use_repair:
            return tree

        repaired_tree, repair_log = repair_expression(
            tree,
            n_variables=X.shape[1],
            X=X,
            max_depth=max_depth,
        )

        repair_stats["total_calls"] += 1

        if repair_log:
            repair_stats["changed_expressions"] += 1
            repair_stats["total_repairs"] += len(repair_log)

            for repair in repair_log:
                repair_type = repair.split(".")[0]

                repair_stats["repair_types"][repair_type] = (
                    repair_stats["repair_types"].get(repair_type, 0) + 1
                )

        return repaired_tree

    # Generate the initial population.
    population = initialize_population(
        population_size=population_size,
        n_variables=X.shape[1],
        max_depth=max_depth,
    )

    population = [
        maybe_repair(individual)
        for individual in population
    ]

    best_tree = None
    best_score = float("inf")
    best_rmse = float("inf")
    history = []

    for generation in range(generations):

        # Calculate prediction errors.
        rmse_scores = [
            calculate_rmse(individual, X, y)
            for individual in population
        ]

        # Calculate complexity-aware fitness.
        fitness_scores = [
            calculate_fitness(
                individual,
                X,
                y,
                complexity_weight=complexity_weight,
                rmse=rmse,
            )
            for individual, rmse in zip(population, rmse_scores)
        ]

        # Find the best individual according to combined fitness.
        best_index = int(np.argmin(fitness_scores))
        generation_best_score = fitness_scores[best_index]

        if generation_best_score < best_score:
            best_score = generation_best_score
            best_tree = population[best_index].copy()
            best_rmse = rmse_scores[best_index]

        history.append(best_rmse)

        if generation % 5 == 0 or generation == generations - 1:
            print(
                f"Generation {generation + 1}/{generations} | "
                f"Best Fitness: {best_score:.6f} | "
                f"Best RMSE: {best_rmse:.6f} | "
                f"Size: {best_tree.size()} | " # type: ignore
                f"Equation: {best_tree}"
            )

        # Preserve the best solution found so far.
        new_population = [best_tree.copy()] # type: ignore

        while len(new_population) < population_size:

            parent1 = tournament_selection(
                population, fitness_scores, tournament_size
            )
            parent2 = tournament_selection(
                population, fitness_scores, tournament_size
            )

            # Crossover.
            if random.random() < crossover_rate:
                child1, child2 = crossover(
                    parent1, parent2, max_depth
                )
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            # Mutation.
            if random.random() < mutation_rate:
                child1 = mutate(child1, X.shape[1], max_depth)

            if random.random() < mutation_rate:
                child2 = mutate(child2, X.shape[1], max_depth)

            # Repair offspring before numerical optimization.
            child1 = maybe_repair(child1)
            child2 = maybe_repair(child2)

            # Optimize numerical constants in selected offspring.
            if random.random() < constant_optimization_rate:
                child1 = optimize_constants(
                    child1,
                    X,
                    y,
                    max_iterations=constant_optimization_iterations,
                )

            if random.random() < constant_optimization_rate:
                child2 = optimize_constants(
                    child2,
                    X,
                    y,
                    max_iterations=constant_optimization_iterations,
                )

            # Repair again in case optimization created invalid values.
            child1 = maybe_repair(child1)
            child2 = maybe_repair(child2)

            new_population.append(child1)

            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population

    # Display repair statistics.
    if use_repair:
        print("\nRepair Statistics:")
        print(f"Total repair calls: {repair_stats['total_calls']}")
        print(
            f"Expressions changed: "
            f"{repair_stats['changed_expressions']}"
        )
        print(f"Total repair operations: {repair_stats['total_repairs']}")
        print(f"Repair types: {repair_stats['repair_types']}")

        if repair_stats["total_calls"] > 0:
            repair_percentage = (
                repair_stats["changed_expressions"]
                / repair_stats["total_calls"]
            ) * 100

            print(
                f"Percentage of calls that changed expressions: "
                f"{repair_percentage:.2f}%"
            )

    return best_tree, best_rmse, history
