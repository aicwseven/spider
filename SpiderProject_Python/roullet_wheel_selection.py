import numpy as np


def roulette_wheel_selection(pop, fitness):
    """Chooses 1 parent per population slot using probability-adjusted
    roulette wheel selection.

    Higher fitness meens a higher probability of selection, but every
    chromosome has a chance of being selected.
    Returns the parents and the row number of each winner.
    """
    n , n_genes = pop.shape
    parents = np.zeros((n, n_genes))
    winners = np.zeros(n, dtype = int)

    # Adjust fitness values to ensure positive selection probabilities
    adjusted_fitness = fitness - np.min(fitness)

    # Add a small constant to avoid zero  probabilities
    adjusted_fitness = adjusted_fitness + 1e-10

    # Calculate the probability of selecting each chromosome
    probabilities = adjusted_fitness / np.sum(adjusted_fitness)


    for i in range(n):
        winner = np.random.choice(n, p=probabilities)
        winners[i] = winner
        parents[i, :] = pop[winners[i], :]

    return parents, winners