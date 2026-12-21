"""Genetic programming algorithm for symbolic equation discovery."""

import random
import time
import tracemalloc

import numpy as np

from ..expression.repair import repair_expression
from ..expression.validation import validate_expression
from .constant_optimization import (
    LBFGS_MAX_ITERATIONS,
    optimize_constants,
)
from .constant_optimization import SUPPORTED_METHODS as OPTIMIZATION_METHODS
from .fitness import calculate_fitness, calculate_mdl_bic, calculate_rmse
from .initialization import initialize_population
from .operators import crossover, mutate
from .selection import tournament_selection

ABLATION_VARIANTS = {
    "vanilla": {
        "use_repair": False,
        "use_complexity": False,
        "complexity_metric": "none",
    },
    "repair_only": {
        "use_repair": True,
        "use_complexity": False,
        "complexity_metric": "none",
    },
    "complexity_only": {
        "use_repair": False,
        "use_complexity": True,
        "complexity_metric": "mdl_bic",
    },
    "full": {
        "use_repair": True,
        "use_complexity": True,
        "complexity_metric": "mdl_bic",
    },
}

COMPLEXITY_METRICS = {"none", "linear", "mdl_bic"}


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
    return_diagnostics=False,
    variable_dimensions=None,
    constant_optimization_method="nelder-mead",
    max_evaluations=None,
    variant=None,
    use_complexity=None,
    complexity_metric="linear",
    optimize_elites_only=False,
):
    """Evolve expression trees using genetic programming.

    Supports:
        - Optional expression validity repair.
        - Complexity-aware fitness.
        - Optional numerical constant optimization.
        - Optional validation diagnostics.
        - Generated-tree and invalid-tree tracking.

    Diagnostic definitions:
        generated_trees:
            Initial population size plus all offspring created.
            Both offspring count, even if one is not retained.

        expressions_checked:
            Number of candidate-processing operations.

        invalid_before_repair:
            Number of invalid trees before repair.

        repaired_trees:
            Number of individual trees actually changed by repair.

        invalid_after_repair:
            Number of invalid trees remaining after repair.

    Returns:
        Default:
            best_tree, best_rmse, history

        If return_diagnostics=True:
            best_tree, best_rmse, history, diagnostics
    """

    # ---------------------------------------------------------
    # 1. Validate configuration parameters
    # ---------------------------------------------------------

    if not isinstance(use_repair, bool):
        raise ValueError("use_repair must be True or False.")

    if not isinstance(optimize_elites_only, bool):
        raise ValueError("optimize_elites_only must be True or False.")

    if use_complexity is not None and not isinstance(use_complexity, bool):
        raise ValueError("use_complexity must be True, False, or None.")

    if variant is not None:
        normalized_variant = str(variant).strip().lower()
        if normalized_variant not in ABLATION_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. "
                f"Choose from: {', '.join(ABLATION_VARIANTS)}"
            )
        preset = ABLATION_VARIANTS[normalized_variant]
        use_repair = preset["use_repair"]
        use_complexity = preset["use_complexity"]
        complexity_metric = preset["complexity_metric"]
    else:
        normalized_variant = None

    normalized_complexity_metric = str(complexity_metric).strip().lower()
    if normalized_complexity_metric not in COMPLEXITY_METRICS:
        raise ValueError(
            f"Unsupported complexity_metric '{complexity_metric}'. "
            f"Choose from: {', '.join(sorted(COMPLEXITY_METRICS))}"
        )

    if use_complexity is False:
        effective_complexity_weight = 0.0
        effective_complexity_metric = "none"
    elif use_complexity is True:
        effective_complexity_weight = complexity_weight
        effective_complexity_metric = (
            "mdl_bic"
            if normalized_complexity_metric == "none"
            else normalized_complexity_metric
        )
    else:
        # Backward-compatible default: preserve original linear fitness.
        effective_complexity_weight = complexity_weight
        effective_complexity_metric = normalized_complexity_metric

    if not isinstance(return_diagnostics, bool):
        raise ValueError("return_diagnostics must be True or False.")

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
        raise ValueError("constant_optimization_rate must be between 0 and 1.")

    if tournament_size < 1:
        raise ValueError("tournament_size must be at least 1.")

    if constant_optimization_iterations < 1:
        raise ValueError("constant_optimization_iterations must be at least 1.")

    normalized_opt_method = str(constant_optimization_method).strip().lower()
    if normalized_opt_method not in OPTIMIZATION_METHODS:
        raise ValueError(
            f"Unsupported constant_optimization_method "
            f"'{constant_optimization_method}'. "
            f"Choose from: {', '.join(sorted(OPTIMIZATION_METHODS))}"
        )

    if max_evaluations is not None:
        if not isinstance(max_evaluations, (int, np.integer)) or max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer or None.")
        max_evaluations = int(max_evaluations)

    effective_opt_iterations = (
        min(int(constant_optimization_iterations), LBFGS_MAX_ITERATIONS)
        if normalized_opt_method == "l-bfgs-b"
        else int(constant_optimization_iterations)
    )

    if not np.isfinite(complexity_weight) or complexity_weight < 0:
        raise ValueError("complexity_weight must be non-negative and finite.")

    # ---------------------------------------------------------
    # 2. Initialize random generators and input data
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # 3. Initialize repair statistics
    # ---------------------------------------------------------

    repair_stats = {
        "total_calls": 0,
        "changed_expressions": 0,
        "repaired_trees": 0,
        "total_repairs": 0,
        "repair_types": {},
    }

    # ---------------------------------------------------------
    # 4. Initialize validation diagnostics
    # ---------------------------------------------------------

    diagnostics = {
        "generated_trees": 0,
        "expressions_checked": 0,
        "validation_checks_before": 0,
        "validation_checks_after": 0,
        "invalid_before_repair": 0,
        "repaired_trees": 0,
        "invalid_after_repair": 0,
        "invalid_before_reasons": {},
        "invalid_after_reasons": {},
        "optimization_method": normalized_opt_method,
        "optimization_max_iterations": effective_opt_iterations,
        "optimization_calls": 0,
        "optimization_iterations": 0,
        "function_evaluations": 0,
        "gradient_evaluations": 0,
        "total_evaluations": 0,
        "evaluation_budget": max_evaluations,
        "budget_exhausted": False,
        "variant": normalized_variant,
        "use_repair": use_repair,
        "use_complexity": use_complexity
        if use_complexity is not None
        else (effective_complexity_weight > 0),
        "complexity_metric": effective_complexity_metric,
        "generation_log": [],
        "peak_memory_mb": 0.0,
        "mean_generation_time_seconds": 0.0,
    }

    # Track Python heap usage without clobbering an outer tracemalloc session.
    started_tracemalloc = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tracemalloc = True
    else:
        tracemalloc.reset_peak()

    def remaining_budget():
        if max_evaluations is None:
            return None
        return max(0, max_evaluations - diagnostics["total_evaluations"])

    def record_opt_stats(opt_stats):
        diagnostics["optimization_calls"] += 1
        diagnostics["optimization_iterations"] += opt_stats["iterations"]
        diagnostics["function_evaluations"] += opt_stats["function_evaluations"]
        diagnostics["gradient_evaluations"] += opt_stats["gradient_evaluations"]
        diagnostics["total_evaluations"] = (
            diagnostics["function_evaluations"] + diagnostics["gradient_evaluations"]
        )
        if opt_stats["budget_exhausted"]:
            diagnostics["budget_exhausted"] = True

    def run_constant_optimization(tree):
        remaining = remaining_budget()
        if remaining == 0:
            diagnostics["budget_exhausted"] = True
            return tree

        optimized_tree, opt_stats = optimize_constants(
            tree,
            X,
            y,
            max_iterations=effective_opt_iterations,
            method=normalized_opt_method,
            max_evaluations=remaining,
            return_stats=True,
        )
        record_opt_stats(opt_stats)
        return optimized_tree

    # ---------------------------------------------------------
    # 5. Repair function
    # ---------------------------------------------------------

    def maybe_repair(tree):
        """Repair an expression when repair is enabled."""

        if not use_repair:
            return tree

        repaired_tree, repair_log = repair_expression(
            tree,
            n_variables=X.shape[1],
            X=X,
            max_depth=max_depth,
            variable_dimensions=variable_dimensions,
        )

        repair_stats["total_calls"] += 1

        if repair_log:
            repair_stats["changed_expressions"] += 1
            repair_stats["repaired_trees"] += 1
            repair_stats["total_repairs"] += len(repair_log)

            diagnostics["repaired_trees"] += 1

            for repair in repair_log:
                repair_type = repair.split(".")[0]

                repair_stats["repair_types"][repair_type] = (
                    repair_stats["repair_types"].get(repair_type, 0) + 1
                )

        return repaired_tree

    # ---------------------------------------------------------
    # 6. Record validation results
    # ---------------------------------------------------------

    def record_validation(result, stage):
        """Record validation results before or after repair."""

        if stage == "before":
            diagnostics["validation_checks_before"] += 1
            count_key = "invalid_before_repair"
            reasons_key = "invalid_before_reasons"

        else:
            diagnostics["validation_checks_after"] += 1
            count_key = "invalid_after_repair"
            reasons_key = "invalid_after_reasons"

        if not result["is_valid"]:
            diagnostics[count_key] += 1

            for reason in result["errors"]:
                reasons = diagnostics[reasons_key]
                reasons[reason] = reasons.get(reason, 0) + 1

    # ---------------------------------------------------------
    # 7. Validate and optionally repair one candidate
    # ---------------------------------------------------------

    def process_candidate(tree):
        """Validate, optionally repair, and validate again."""

        before = validate_expression(
            tree,
            X,
            max_depth=max_depth,
            variable_dimensions=variable_dimensions,
        )

        diagnostics["expressions_checked"] += 1
        record_validation(before, "before")

        processed_tree = maybe_repair(tree)

        after = validate_expression(
            processed_tree,
            X,
            max_depth=max_depth,
            variable_dimensions=variable_dimensions,
        )

        record_validation(after, "after")

        return processed_tree

    # ---------------------------------------------------------
    # 8. Generate and process initial population
    # ---------------------------------------------------------

    population = initialize_population(
        population_size=population_size,
        n_variables=X.shape[1],
        max_depth=max_depth,
    )

    # Count every tree in the initial population.
    diagnostics["generated_trees"] += len(population)

    population = [process_candidate(individual) for individual in population]

    # ---------------------------------------------------------
    # 9. Initialize best solution and history
    # ---------------------------------------------------------

    best_tree = None
    best_score = float("inf")
    best_rmse = float("inf")
    history = []
    polished_elites = set()

    # ---------------------------------------------------------
    # 10. Main genetic programming loop
    # ---------------------------------------------------------

    for generation in range(generations):
        gen_start = time.perf_counter()

        # Calculate prediction errors (counting each evaluation in budget).
        rmse_scores = []
        for individual in population:
            remaining = remaining_budget()
            if remaining == 0:
                diagnostics["budget_exhausted"] = True
                rmse_scores.append(float("inf"))
                continue
            rmse = calculate_rmse(individual, X, y)
            diagnostics["function_evaluations"] += 1
            diagnostics["total_evaluations"] = (
                diagnostics["function_evaluations"]
                + diagnostics["gradient_evaluations"]
            )
            rmse_scores.append(rmse)

        # Calculate fitness according to the active ablation switch.
        if effective_complexity_metric == "mdl_bic":
            fitness_scores = [
                calculate_mdl_bic(
                    individual,
                    X,
                    y,
                    rmse=rmse,
                )
                for individual, rmse in zip(population, rmse_scores)
            ]
        else:
            fitness_scores = [
                calculate_fitness(
                    individual,
                    X,
                    y,
                    complexity_weight=(
                        0.0
                        if effective_complexity_metric == "none"
                        else effective_complexity_weight
                    ),
                    rmse=rmse,
                )
                for individual, rmse in zip(population, rmse_scores)
            ]

        # Find the best individual.
        best_index = int(np.argmin(fitness_scores))
        generation_best_score = fitness_scores[best_index]

        if generation_best_score < best_score:
            best_score = generation_best_score
            best_tree = population[best_index].copy()
            best_rmse = rmse_scores[best_index]

        # Memetic elite-only polish: spend gradient budget only on the best
        # discovered structure (never on random low-fitness offspring).
        if (
            optimize_elites_only
            and constant_optimization_rate > 0
            and best_tree is not None
            and not diagnostics["budget_exhausted"]
        ):
            tree_key = best_tree.to_string()
            if tree_key not in polished_elites:
                polished_elites.add(tree_key)
                polished = run_constant_optimization(best_tree)
                polished = process_candidate(polished)
                polished_key = polished.to_string()
                if polished_key != tree_key:
                    polished_elites.add(polished_key)
                    remaining = remaining_budget()
                    if remaining != 0:
                        polished_rmse = calculate_rmse(polished, X, y)
                        diagnostics["function_evaluations"] += 1
                        diagnostics["total_evaluations"] = (
                            diagnostics["function_evaluations"]
                            + diagnostics["gradient_evaluations"]
                        )
                        if effective_complexity_metric == "mdl_bic":
                            polished_score = calculate_mdl_bic(
                                polished, X, y, rmse=polished_rmse
                            )
                        else:
                            polished_score = calculate_fitness(
                                polished,
                                X,
                                y,
                                complexity_weight=(
                                    0.0
                                    if effective_complexity_metric == "none"
                                    else effective_complexity_weight
                                ),
                                rmse=polished_rmse,
                            )
                        if polished_score < best_score:
                            best_score = polished_score
                            best_tree = polished.copy()
                            best_rmse = polished_rmse

        history.append(best_rmse)

        # Display progress.
        if generation % 5 == 0 or generation == generations - 1:
            print(
                f"Generation {generation + 1}/{generations} | "
                f"Best Fitness: {best_score:.6f} | "
                f"Best RMSE: {best_rmse:.6f} | "
                f"Size: {best_tree.size()} | "
                f"Equation: {best_tree}"
            )

        # Preserve the best solution (elitism).
        if diagnostics["budget_exhausted"]:
            gen_elapsed = time.perf_counter() - gen_start
            cur_mem, peak_mem = tracemalloc.get_traced_memory()
            peak_mb = peak_mem / (1024 * 1024)
            diagnostics["peak_memory_mb"] = max(
                diagnostics["peak_memory_mb"], round(peak_mb, 4)
            )
            diagnostics["generation_log"].append(
                {
                    "generation": generation + 1,
                    "best_fitness": float(best_score),
                    "best_rmse": float(best_rmse),
                    "best_size": int(best_tree.size()),
                    "best_depth": int(best_tree.depth()),
                    "time_seconds": round(gen_elapsed, 6),
                    "memory_current_mb": round(cur_mem / (1024 * 1024), 4),
                    "memory_peak_mb": round(peak_mb, 4),
                    "total_evaluations": int(diagnostics["total_evaluations"]),
                }
            )
            break

        new_population = [best_tree.copy()]

        # -----------------------------------------------------
        # 11. Generate offspring
        # -----------------------------------------------------

        while len(new_population) < population_size:
            parent1 = tournament_selection(
                population,
                fitness_scores,
                tournament_size,
            )

            parent2 = tournament_selection(
                population,
                fitness_scores,
                tournament_size,
            )

            # Crossover.
            if random.random() < crossover_rate:
                child1, child2 = crossover(
                    parent1,
                    parent2,
                    max_depth,
                )
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            # Both offspring have now been generated.
            # Count both, even if child2 is not retained later.
            diagnostics["generated_trees"] += 2

            # Mutation.
            if random.random() < mutation_rate:
                child1 = mutate(
                    child1,
                    X.shape[1],
                    max_depth,
                )

            if random.random() < mutation_rate:
                child2 = mutate(
                    child2,
                    X.shape[1],
                    max_depth,
                )

            # Draw both optimization decisions in the same order,
            # regardless of whether the second offspring is retained.
            child1_optimized = random.random() < constant_optimization_rate

            child2_optimized = random.random() < constant_optimization_rate

            # -------------------------------------------------
            # 12. Process first offspring
            # -------------------------------------------------

            child1 = process_candidate(child1)

            if child1_optimized and not optimize_elites_only:
                child1 = run_constant_optimization(child1)

                # Validate and optionally repair after optimization.
                child1 = process_candidate(child1)

            new_population.append(child1)

            # -------------------------------------------------
            # 13. Process second offspring only if retained
            # -------------------------------------------------

            if len(new_population) < population_size:
                child2 = process_candidate(child2)

                if child2_optimized and not optimize_elites_only:
                    child2 = run_constant_optimization(child2)

                    # Validate and optionally repair after optimization.
                    child2 = process_candidate(child2)

                new_population.append(child2)

        population = new_population

        gen_elapsed = time.perf_counter() - gen_start
        cur_mem, peak_mem = tracemalloc.get_traced_memory()
        peak_mb = peak_mem / (1024 * 1024)
        diagnostics["peak_memory_mb"] = max(
            diagnostics["peak_memory_mb"], round(peak_mb, 4)
        )
        diagnostics["generation_log"].append(
            {
                "generation": generation + 1,
                "best_fitness": float(best_score),
                "best_rmse": float(best_rmse),
                "best_size": int(best_tree.size()),
                "best_depth": int(best_tree.depth()),
                "time_seconds": round(gen_elapsed, 6),
                "memory_current_mb": round(cur_mem / (1024 * 1024), 4),
                "memory_peak_mb": round(peak_mb, 4),
                "total_evaluations": int(diagnostics["total_evaluations"]),
            }
        )

    if started_tracemalloc:
        tracemalloc.stop()

    if diagnostics["generation_log"]:
        diagnostics["mean_generation_time_seconds"] = round(
            sum(g["time_seconds"] for g in diagnostics["generation_log"])
            / len(diagnostics["generation_log"]),
            6,
        )

    # ---------------------------------------------------------
    # 14. Display repair statistics
    # ---------------------------------------------------------

    if use_repair:
        print("\nRepair Statistics:")

        print(f"Total repair calls: {repair_stats['total_calls']}")

        print(f"Expressions changed: {repair_stats['changed_expressions']}")

        print(f"Repaired trees: {repair_stats['repaired_trees']}")

        print(f"Total repair operations: {repair_stats['total_repairs']}")

        print(f"Repair types: {repair_stats['repair_types']}")

        if repair_stats["total_calls"] > 0:
            repair_percentage = (
                repair_stats["repaired_trees"] / repair_stats["total_calls"]
            ) * 100

            print(
                f"Percentage of calls that changed expressions: "
                f"{repair_percentage:.2f}%"
            )

    # ---------------------------------------------------------
    # 15. Calculate diagnostic summary
    # ---------------------------------------------------------

    diagnostics["repair_stats"] = repair_stats

    invalid_before = diagnostics["invalid_before_repair"]
    invalid_after = diagnostics["invalid_after_repair"]

    checks_before = diagnostics["validation_checks_before"]
    checks_after = diagnostics["validation_checks_after"]

    # Calculate invalid-tree rates using the number of trees
    # actually validated at each stage.
    diagnostics["invalid_rate_before_pct"] = (
        (invalid_before / checks_before) * 100 if checks_before > 0 else 0.0
    )

    diagnostics["invalid_rate_after_pct"] = (
        (invalid_after / checks_after) * 100 if checks_after > 0 else 0.0
    )

    # Calculate the percentage of invalid trees fixed by repair.
    if invalid_before > 0:
        diagnostics["repair_success_rate"] = (
            (invalid_before - invalid_after) / invalid_before
        ) * 100
    else:
        diagnostics["repair_success_rate"] = None

    # ---------------------------------------------------------
    # 16. Return results
    # ---------------------------------------------------------

    if return_diagnostics:
        return best_tree, best_rmse, history, diagnostics

    # Maintain compatibility with existing experiments.
    return best_tree, best_rmse, history
