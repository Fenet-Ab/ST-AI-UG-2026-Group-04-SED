
"""Genetic programming algorithm for symbolic equation discovery."""

import random
import time
from dataclasses import dataclass

import numpy as np

from .initialization import initialize_population
from .selection import tournament_selection
from .operators import mutate, crossover
from .fitness import (
    INVALID_FITNESS,
    calculate_rmse,
    calculate_fitness,
    calculate_mdl_bic,
)
from .constant_optimization import (
    optimize_constants,
    LBFGS_MAX_ITERATIONS,
    SUPPORTED_METHODS as OPTIMIZATION_METHODS,
)
from ..expression.repair import repair_expression
from ..expression.tree import ExpressionTree
from ..expression.unit_bridge import UnitBridge
from ..expression.validation import validate_expression


@dataclass
class Candidate:
    """A processed expression with its validity.

    predictions holds its values on the training inputs, or None if they have
    to be computed when needed.
    """

    tree: ExpressionTree
    is_valid: bool
    predictions: np.ndarray | None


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
    "repair_linear": {
        "use_repair": True,
        "use_complexity": True,
        "complexity_metric": "linear",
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

# How many copies per population member may be refused in one generation.
REFUSALS_PER_MEMBER = 5

# Stop after this many successive generations without a new expression.
CONVERGED_GENERATIONS = 50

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
    target_dimension=None,
    reject_invalid=False,
    unique_population=False,
):
    """Evolve expression trees using genetic programming.

    Supports:
        - Optional expression validity repair.
        - Complexity-aware fitness.
        - Optional numerical constant optimization.
        - Optional validation diagnostics.
        - Generated-tree and invalid-tree tracking.

    Handling of invalid expressions:
        use_repair=True repairs them. reject_invalid=True discards them: they
        receive INVALID_FITNESS and are never evaluated on the training data,
        so they consume no evaluation budget. A tree that repair could not fix
        is rejected as well. With both off, invalid trees compete normally
        through the protected evaluator.

    unique_population=True keeps at most one copy of an expression in each
    generation, so that the population cannot converge to a single one.

    An expression that was evaluated before, with the same constants, keeps
    its stored result and is not charged to max_evaluations again.

    target_dimension is the seven-component SI unit of y. When supplied, an
    expression is valid only if its own unit equals it.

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

    if not isinstance(reject_invalid, bool):
        raise ValueError("reject_invalid must be True or False.")

    if not isinstance(unique_population, bool):
        raise ValueError("unique_population must be True or False.")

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

    if (
        target_dimension is not None
        and variable_dimensions is not None
        and not UnitBridge(variable_dimensions, X).can_reach(target_dimension)
    ):
        raise ValueError(
            "No product of the inputs has the target's unit without dividing "
            "by, or taking a root of, an input that is unsafe for it on the "
            "training data. Check the units, or omit target_dimension."
        )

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
        raise ValueError(
            "complexity_weight must be non-negative and finite."
        )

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
        "repeated_expressions": 0,
        "budget_exhausted": False,
        "variant": normalized_variant,
        "use_repair": use_repair,
        "reject_invalid": reject_invalid,
        "use_complexity": use_complexity if use_complexity is not None else (effective_complexity_weight > 0),
        "complexity_metric": effective_complexity_metric,
        "generation_log": [],
        "mean_generation_time_seconds": 0.0,
    }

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
            diagnostics["function_evaluations"]
            + diagnostics["gradient_evaluations"]
        )
        if opt_stats["budget_exhausted"]:
            diagnostics["budget_exhausted"] = True

    # RMSE of every evaluated expression.
    measured = {}
    # Results of validation, without the predictions. Repair results are not
    # kept, because repair chooses among several conversions at random.
    validated = {}
    # Results of constant optimization: text before -> tree after.
    fitted = {}

    def run_constant_optimization(tree):
        key = tree.to_string()
        if key in fitted:
            return fitted[key]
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
            variable_dimensions=variable_dimensions,
        )
        record_opt_stats(opt_stats)
        fitted[key] = optimized_tree
        return optimized_tree

    # ---------------------------------------------------------
    # 5. Repair function
    # ---------------------------------------------------------

    def repair(tree):
        """Repair an invalid expression and record what was changed."""

        repaired_tree, repair_log = repair_expression(
            tree,
            n_variables=X.shape[1],
            X=X,
            max_depth=max_depth,
            variable_dimensions=variable_dimensions,
            target_dimension=target_dimension,
        )

        repair_stats["total_calls"] += 1

        if repair_log:
            repair_stats["changed_expressions"] += 1
            repair_stats["repaired_trees"] += 1
            repair_stats["total_repairs"] += len(repair_log)

            diagnostics["repaired_trees"] += 1

            for entry in repair_log:
                repair_type = entry.split(".")[0]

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

    def validate(tree):
        key = tree.to_string()
        if key in validated:
            return validated[key]
        result = validate_expression(
            tree,
            X,
            max_depth=max_depth,
            variable_dimensions=variable_dimensions,
            target_dimension=target_dimension,
        )
        # Predictions are too large to keep for every expression.
        validated[key] = {**result, "predictions": None}
        return result

    def process_candidate(tree):
        """Validate a tree, repair it if needed, and validate it again."""

        result = validate(tree)
        diagnostics["expressions_checked"] += 1
        record_validation(result, "before")

        if use_repair and not result["is_valid"]:
            tree = repair(tree)
            result = validate(tree)

        record_validation(result, "after")

        return Candidate(tree, result["is_valid"], result["predictions"])

    def score(tree, rmse):
        """Return the fitness of a tree under the active objective."""
        if effective_complexity_metric == "mdl_bic":
            return calculate_mdl_bic(tree, X, y, rmse=rmse)
        return calculate_fitness(
            tree,
            X,
            y,
            complexity_weight=(
                0.0
                if effective_complexity_metric == "none"
                else effective_complexity_weight
            ),
            rmse=rmse,
        )

    def evaluate_candidate(candidate):
        """Return the training RMSE of a candidate.

        Only a new expression is charged to the budget.
        """
        if not candidate.is_valid and (use_repair or reject_invalid):
            return INVALID_FITNESS

        key = candidate.tree.to_string()
        if key in measured:
            diagnostics["repeated_expressions"] += 1
            return measured[key]

        if remaining_budget() == 0:
            diagnostics["budget_exhausted"] = True
            return float("inf")

        diagnostics["function_evaluations"] += 1
        diagnostics["total_evaluations"] = (
            diagnostics["function_evaluations"]
            + diagnostics["gradient_evaluations"]
        )
        # calculate_rmse evaluates the tree if its predictions were not kept.
        rmse = calculate_rmse(
            candidate.tree, X, y, predictions=candidate.predictions
        )
        measured[key] = rmse
        return rmse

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

    population = [
        process_candidate(individual)
        for individual in population
    ]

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

    generations_without_evaluation = 0

    for generation in range(generations):
        gen_start = time.perf_counter()
        evaluations_before = diagnostics["total_evaluations"]

        # Calculate prediction errors (counting each evaluation in budget).
        rmse_scores = [
            evaluate_candidate(candidate) for candidate in population
        ]
        fitness_scores = [
            score(candidate.tree, rmse)
            for candidate, rmse in zip(population, rmse_scores)
        ]

        # A population that yields only known expressions has converged.
        if diagnostics["total_evaluations"] > evaluations_before:
            generations_without_evaluation = 0
        else:
            generations_without_evaluation += 1

        # Find the best individual.
        best_index = int(np.argmin(fitness_scores))
        generation_best_score = fitness_scores[best_index]

        if generation_best_score < best_score:
            best_score = generation_best_score
            best = population[best_index]
            best_tree = best.tree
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
                polished = process_candidate(
                    run_constant_optimization(best_tree)
                )
                polished_key = polished.tree.to_string()
                if polished_key != tree_key:
                    polished_elites.add(polished_key)
                    if remaining_budget() != 0:
                        polished_rmse = evaluate_candidate(polished)
                        polished_score = score(polished.tree, polished_rmse)
                        if polished_score < best_score:
                            best_score = polished_score
                            best = polished
                            best_tree = best.tree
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
        if (
            diagnostics["budget_exhausted"]
            or generations_without_evaluation >= CONVERGED_GENERATIONS
        ):
            gen_elapsed = time.perf_counter() - gen_start
            diagnostics["generation_log"].append({
                "generation": generation + 1,
                "best_fitness": float(best_score),
                "best_rmse": float(best_rmse),
                "best_size": int(best_tree.size()),
                "best_depth": int(best_tree.depth()),
                "time_seconds": round(gen_elapsed, 6),
                "total_evaluations": int(diagnostics["total_evaluations"]),
            })
            break

        new_population = [best]
        present = {best.tree.to_string()}
        # Copies are only refused for a while, so that a generation ends even
        # if the search space has fewer expressions than the population.
        refusals_left = (
            REFUSALS_PER_MEMBER * population_size if unique_population else 0
        )

        def is_refused(tree):
            """Whether the tree is a copy that may not join the generation."""
            nonlocal refusals_left
            if refusals_left == 0:
                return False
            key = tree.to_string()
            if key in present:
                refusals_left -= 1
                return True
            present.add(key)
            return False
        trees = [candidate.tree for candidate in population]

        # -----------------------------------------------------
        # 11. Generate offspring
        # -----------------------------------------------------

        while len(new_population) < population_size:

            parent1 = tournament_selection(
                trees,
                fitness_scores,
                tournament_size,
            )

            parent2 = tournament_selection(
                trees,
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
            child1_optimized = (
                random.random() < constant_optimization_rate
            )

            child2_optimized = (
                random.random() < constant_optimization_rate
            )

            # -------------------------------------------------
            # 12. Process first offspring
            # -------------------------------------------------

            child1 = process_candidate(child1)

            if child1_optimized and not optimize_elites_only:
                child1 = run_constant_optimization(child1.tree)

                # Validate and optionally repair after optimization.
                child1 = process_candidate(child1)

            if not is_refused(child1.tree):
                new_population.append(child1)

            # -------------------------------------------------
            # 13. Process second offspring only if retained
            # -------------------------------------------------

            if len(new_population) < population_size:

                child2 = process_candidate(child2)

                if child2_optimized and not optimize_elites_only:
                    child2 = run_constant_optimization(child2.tree)

                    # Validate and optionally repair after optimization.
                    child2 = process_candidate(child2)

                if not is_refused(child2.tree):
                    new_population.append(child2)

        population = new_population

        gen_elapsed = time.perf_counter() - gen_start
        diagnostics["generation_log"].append({
            "generation": generation + 1,
            "best_fitness": float(best_score),
            "best_rmse": float(best_rmse),
            "best_size": int(best_tree.size()),
            "best_depth": int(best_tree.depth()),
            "time_seconds": round(gen_elapsed, 6),
            "total_evaluations": int(diagnostics["total_evaluations"]),
        })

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

        print(
            f"Total repair calls: {repair_stats['total_calls']}"
        )

        print(
            f"Expressions changed: "
            f"{repair_stats['changed_expressions']}"
        )

        print(
            f"Repaired trees: "
            f"{repair_stats['repaired_trees']}"
        )

        print(
            f"Total repair operations: "
            f"{repair_stats['total_repairs']}"
        )

        print(
            f"Repair types: {repair_stats['repair_types']}"
        )

        if diagnostics["expressions_checked"] > 0:
            repair_percentage = (
                repair_stats["repaired_trees"]
                / diagnostics["expressions_checked"]
            ) * 100

            print(
                f"Percentage of processed expressions repaired: "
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
        (invalid_before / checks_before) * 100
        if checks_before > 0
        else 0.0
    )

    diagnostics["invalid_rate_after_pct"] = (
        (invalid_after / checks_after) * 100
        if checks_after > 0
        else 0.0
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
