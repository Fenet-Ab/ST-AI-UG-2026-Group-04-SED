
"""
Central configuration for the four-way VRC-GP ablation study.

All four methods use the same GP settings and evaluation budget.
Constant optimization is disabled in every method so that the
effects of repair and complexity can be isolated.
"""

# --------------------------------------------------
# 1. Common GP settings
# --------------------------------------------------

COMMON_CONFIG = {
    "population_size": 40,
    "generations": 20,
    "max_depth": 3,
    "crossover_rate": 0.8,
    "mutation_rate": 0.2,
    "tournament_size": 3,

    # Keep constant optimization disabled for all four methods.
    "constant_optimization_rate": 0.0,
    "constant_optimization_iterations": 25,
}


# --------------------------------------------------
# 2. Experiment settings
# --------------------------------------------------

DATASETS = [
    "I.12.1",
    "I.14.3",
    "I.14.4",
    "I.39.1",
    "II.3.24",
    "II.38.14",
]

RANDOM_SEEDS = list(range(30))


# --------------------------------------------------
# 3. Four ablation configurations
# --------------------------------------------------

ABLATION_CONFIGS = {
    "Vanilla GP": {
        "use_repair": False,
        "complexity_weight": 0.0,
    },

    "GP + Repair": {
        "use_repair": True,
        "complexity_weight": 0.0,
    },

    "GP + Complexity": {
        "use_repair": False,
        "complexity_weight": 0.01,
    },

    "Full VRC-GP": {
        "use_repair": True,
        "complexity_weight": 0.01,
    },
}


# --------------------------------------------------
# 4. Step 5 MDL/BIC 2x2 ablation variant presets
# --------------------------------------------------

ABLATION_VARIANTS = {
    "vanilla": {
        "label": "(a) Vanilla GP",
        "variant": "vanilla",
        "use_repair": False,
        "use_complexity": False,
        "complexity_metric": "none",
    },
    "repair_only": {
        "label": "(b) Repair Only",
        "variant": "repair_only",
        "use_repair": True,
        "use_complexity": False,
        "complexity_metric": "none",
    },
    "complexity_only": {
        "label": "(c) Complexity Penalty Only (MDL/BIC)",
        "variant": "complexity_only",
        "use_repair": False,
        "use_complexity": True,
        "complexity_metric": "mdl_bic",
    },
    "full": {
        "label": "(d) Full VRC-GP (Repair + MDL/BIC)",
        "variant": "full",
        "use_repair": True,
        "use_complexity": True,
        "complexity_metric": "mdl_bic",
    },
}
