import numpy as np


def tournament_selection(pop, fitness, k):
    """Chooses 1 parent per population slot using tournaments of size k.

    Larger k means stronger selection pressure, but diversity is lost faster.
    Returns the parents and the row number of each winner.
    """
    n, n_genes = pop.shape
    parents = np.zeros((n, n_genes))
    winners = np.zeros(n, dtype=int)

    for i in range(n):
        competitors = np.random.permutation(n)[:k]  # k different random chromosomes
        best = np.argmax(fitness[competitors])      # the fittest one wins
        winners[i] = competitors[best]
        parents[i, :] = pop[winners[i], :]

    return parents, winners
