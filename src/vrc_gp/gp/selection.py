"""Selection methods for genetic programming."""

import random

from ..expression import ExpressionTree


def tournament_selection(
    population: list[ExpressionTree],
    fitness_scores: list[float],
    tournament_size: int = 3,
) -> ExpressionTree:
    """Select the best individual from a randomly sampled tournament.

    Lower fitness scores represent better individuals.
    Returns a copy so later genetic operations do not modify
    the original population.
    """

    if not population:
        raise ValueError("Population cannot be empty.")

    if len(population) != len(fitness_scores):
<<<<<<< HEAD
        raise ValueError(
            "Population and fitness_scores must have equal lengths."
        )
=======
        raise ValueError("Population and fitness_scores must have equal lengths.")
>>>>>>> ee139402ca71ff0a9e4a928710754b496be46eac

    if tournament_size < 1:
        raise ValueError("tournament_size must be positive.")

    tournament_size = min(tournament_size, len(population))

    candidates = random.sample(
        range(len(population)),
        tournament_size,
    )

    winner_index = min(
        candidates,
        key=lambda index: fitness_scores[index],
    )

    return population[winner_index].copy()
