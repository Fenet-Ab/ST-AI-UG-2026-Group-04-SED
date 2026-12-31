"""AI Feynman baseline adapter: brute force, neural network, symmetries."""

import json

import numpy as np

from .container import ContainerBaseline, is_image_available


AI_FEYNMAN_IMAGE = "vrcgp-aifeynman"

# Unit vectors list the powers of m, kg, s, A, K, mol and cd.
UNIT_COUNT = 7


def is_ai_feynman_available() -> bool:
    """Return True if the container image has been built."""
    return is_image_available(AI_FEYNMAN_IMAGE)


class AIFeynmanBaseline(ContainerBaseline):
    """Adapter for AI Feynman 2.0, limited by time.

    AI Feynman fits a neural network to find symmetries and tests millions of
    short expressions by brute force on a few samples each. An evaluation on
    the training data is not its unit of work, so it has a time limit in place
    of the evaluation budget and reports no evaluation count. With units, its
    dimensional analysis first reduces the problem to dimensionless inputs.
    """

    image = AI_FEYNMAN_IMAGE
    method = "ai_feynman"

    def __init__(
        self,
        time_limit=600,
        brute_force_seconds=10,
        polynomial_degree=3,
        network_epochs=500,
        random_seed=42,
        max_evaluations=10_000,
        variable_dimensions=None,
        target_dimension=None,
    ):
        super().__init__(
            random_seed, max_evaluations, timeout_seconds=time_limit + 120
        )
        units = None
        if target_dimension is not None:
            units = [
                [float(power) for power in unit]
                for unit in (*variable_dimensions, target_dimension)
            ]
            if any(len(unit) != UNIT_COUNT for unit in units):
                raise ValueError("Units need seven components.")
            if not np.any(units):
                # All quantities are dimensionless: there is nothing to use.
                units = None
        self.settings = {
            "time_limit": time_limit,
            "brute_force_seconds": brute_force_seconds,
            "polynomial_degree": polynomial_degree,
            "network_epochs": network_epochs,
            "units": units,
            "seed": random_seed,
        }

    def write_input(self, folder, X, y):
        np.savetxt(
            folder / "train.csv", np.column_stack((X, y)), delimiter=",",
            fmt="%.17g",
        )
        (folder / "settings.json").write_text(json.dumps(self.settings))
