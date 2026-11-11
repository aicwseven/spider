import numpy as np


def mutate(offspring, pm, sigma, lb, ub):
    """Gaussian mutation: each gene has probability pm of a small random change."""
    mask = np.random.rand(*offspring.shape) < pm         # our genes that mutate
    noise = sigma * np.random.randn(*offspring.shape)    # size of the changes
    mutated = offspring + mask * noise
    return np.clip(mutated, lb, ub)                      # will keep within our limits
