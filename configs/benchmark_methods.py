"""Every method compared in the paper, built from one shared configuration.

The registry has two groups. COMPARISON_METHODS are VRC-GP and its baselines.
ABLATION_METHODS are VRC-GP with exactly one component changed, so that each
difference from "Full VRC-GP" is attributable to that component.
"""

import math

import numpy as np

from src.vrc_gp.baselines import (
    AIFeynmanBaseline,
    FullVRCGPBaseline,
    GPLearnBaseline,
    OperonBaseline,
    ParsimonyPressureGPBaseline,
    PySRBaseline,
    StandardGPBaseline,
    UDSRBaseline,
)
from src.vrc_gp.data_loader import list_problems


MAX_DEPTH = 8


def tuning_equations(count=20):
    """The random Feynman equations on which every method was tuned."""
    names = sorted(list_problems("feynman"))
    chosen = np.random.default_rng(0).choice(len(names), count, replace=False)
    return [names[i] for i in sorted(chosen)]


COMPARISON_METHODS = [
    "Full VRC-GP",
    "Standard GP",
    "Parsimony Pressure GP",
    "gplearn",
    "Operon",
    "PySR",
    "PySR (units)",
    "uDSR",
    "AI Feynman",
]

ABLATION_METHODS = {
    # Invalid trees compete through the protected evaluator.
    "VRC-GP, no validity handling": {
        "variant": "complexity_only",
    },
    # Invalid trees are discarded instead of repaired.
    "VRC-GP, reject instead of repair": {
        "variant": "complexity_only",
        "reject_invalid": True,
    },
    # Repair enforces consistency inside the tree but ignores the target unit.
    "VRC-GP, target unit ignored": {
        "target_dimension": None,
    },
    # NRMSE + 0.01 * nodes instead of the MDL/BIC objective.
    "VRC-GP, linear size penalty": {
        "variant": "repair_linear",
    },
    "VRC-GP, no size penalty": {
        "variant": "repair_only",
    },
    # L-BFGS-B on the mean squared error, the method of the first version.
    "VRC-GP, L-BFGS-B constants": {
        "constant_optimization_method": "l-bfgs-b",
    },
    "VRC-GP, no constant optimization": {
        "constant_optimization_rate": 0.0,
    },
    # Copies of an expression may fill the population.
    "VRC-GP, copies allowed": {
        "unique_population": False,
    },
}

METHOD_NAMES = COMPARISON_METHODS + list(ABLATION_METHODS)

# Methods that need a Julia runtime (about 1 GB of memory per worker).
JULIA_METHODS = {"PySR", "PySR (units)"}

# Methods that run in a container built from external/<tool>/Dockerfile.
CONTAINER_METHODS = {"uDSR", "AI Feynman"}


def population_size(budget):
    """Balance population size and number of generations: both ~ sqrt(B)."""
    return max(10, round(math.sqrt(budget)))


# Chosen by scripts/tune_pysr.py from 32 settings on validation data of 20
# Feynman equations (results/revision/pysr_tuning/chosen.json).
PYSR_SETTINGS = {
    "populations": 1,
    "population_size": 100,
    "tournament_size": 5,
    "maxsize": 20,
    "target_iterations": 20,
    "search_options": {
        "model_selection": "accuracy",
        "optimize_probability": 0.5,
        "weight_optimize": 0.02,
        "optimizer_nrestarts": 0,
        "adaptive_parsimony_scaling": 20.0,
        "parsimony": 0.0,
        "precision": 32,
    },
}
PYSR_UNITS_SETTINGS = {
    "populations": 4,
    "population_size": 27,
    "tournament_size": 15,
    "maxsize": 30,
    "target_iterations": 20,
    "search_options": {
        "model_selection": "accuracy",
        "optimize_probability": 0.14,
        "weight_optimize": 0.0,
        "optimizer_nrestarts": 2,
        "adaptive_parsimony_scaling": 1040.0,
        "parsimony": 0.0,
        "precision": 32,
        # Exponents may be a constant or a variable, not an expression.
        "constraints": {"^": (-1, 1)},
    },
}


def requires_units(method_name):
    """Return whether a method only differs from another when units exist."""
    return method_name in {"PySR (units)", "VRC-GP, target unit ignored"}


def create_method(
    method_name, seed, budget, variable_dimensions=None, target_dimension=None
):
    """Create one fresh, unfitted method for a single run."""

    if requires_units(method_name) and target_dimension is None:
        raise ValueError(f"{method_name} needs unit metadata.")

    size = population_size(budget)
    gp = {
        "population_size": size,
        # The evaluation budget is the stopping rule.
        "generations": budget,
        "max_depth": MAX_DEPTH,
        "random_seed": seed,
        "max_evaluations": budget,
        "variable_dimensions": variable_dimensions,
        "target_dimension": target_dimension,
    }

    if method_name == "Full VRC-GP":
        return FullVRCGPBaseline(**gp)
    if method_name in ABLATION_METHODS:
        return FullVRCGPBaseline(**{**gp, **ABLATION_METHODS[method_name]})
    if method_name == "Standard GP":
        return StandardGPBaseline(**gp)
    if method_name == "Parsimony Pressure GP":
        return ParsimonyPressureGPBaseline(**gp)
    if method_name == "gplearn":
        return GPLearnBaseline(
            population_size=size,
            generations=budget,
            random_seed=seed,
            max_evaluations=budget,
        )
    if method_name == "Operon":
        return OperonBaseline(random_seed=seed, max_evaluations=budget)
    if method_name == "PySR":
        return PySRBaseline(
            random_seed=seed, max_evaluations=budget, **PYSR_SETTINGS
        )
    if method_name == "PySR (units)":
        return PySRBaseline(
            random_seed=seed,
            max_evaluations=budget,
            variable_dimensions=variable_dimensions,
            target_dimension=target_dimension,
            **PYSR_UNITS_SETTINGS,
        )

    if method_name == "uDSR":
        # Chosen by scripts/tune_container_method.py: the policy network and the linear
        # fits without the genetic programming steps in between.
        return UDSRBaseline(
            random_seed=seed,
            max_evaluations=budget,
            batch_size=200,
            gp_generations=0,
        )
    if method_name == "AI Feynman":
        # Chosen by scripts/tune_container_method.py.
        return AIFeynmanBaseline(
            time_limit=300,
            brute_force_seconds=10,
            random_seed=seed,
            max_evaluations=budget,
            variable_dimensions=variable_dimensions,
            target_dimension=target_dimension,
        )

    raise ValueError(f"Unknown method: {method_name}")
