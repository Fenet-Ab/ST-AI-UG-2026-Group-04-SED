"""uDSR baseline adapter: policy network, genetic programming, polynomials."""

import json

import numpy as np

from .container import ContainerBaseline, is_image_available
from .operator_set import UDSR_FUNCTIONS


UDSR_IMAGE = "vrcgp-udsr"


def is_udsr_available() -> bool:
    """Return True if the container image has been built."""
    return is_image_available(UDSR_IMAGE)


class UDSRBaseline(ContainerBaseline):
    """Adapter for uDSR (unified deep symbolic regression).

    A recurrent network samples expressions, genetic programming improves
    them, and the network learns from the best. The "poly" token stands for a
    polynomial of the inputs that is fitted by linear least squares. uDSR
    counts one evaluation per expression; the least-squares fits are not
    counted, which favours it. The published package contains neither the
    pretrained network nor the AI Feynman step of the uDSR paper.
    """

    image = UDSR_IMAGE
    method = "udsr"

    def __init__(
        self,
        batch_size=100,
        gp_generations=10,
        epsilon=0.05,
        learning_rate=0.0005,
        max_length=30,
        polynomial_degree=3,
        polynomial_terms=None,
        random_seed=42,
        max_evaluations=10_000,
        timeout_seconds=1700,
    ):
        super().__init__(random_seed, max_evaluations, timeout_seconds)
        self.settings = {
            "batch_size": batch_size,
            "gp_generations": gp_generations,
            "epsilon": epsilon,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "polynomial_degree": polynomial_degree,
            "polynomial_terms": polynomial_terms,
            "function_set": list(UDSR_FUNCTIONS),
            "seed": random_seed,
            "max_evaluations": max_evaluations,
        }

    def write_input(self, folder, X, y):
        np.savetxt(
            folder / "train.csv", np.column_stack((X, y)), delimiter=",",
            fmt="%.17g",
        )
        (folder / "settings.json").write_text(json.dumps(self.settings))
