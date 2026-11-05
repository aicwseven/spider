import numpy as np
#Crossover is our “breeding” step. It's taking pairs of parents and swaps their ends to make two children, 
#so good parts of different poses can end up combined in one chromosome.

def crossover(parents, pc, whole_legs):
#One point crossover on consecutive pairs of parents.

#pc: probability that a pair is crossed (otherwise copied unchanged)
#whole_legs: if its True = cut only between legs, if its False = cut anywhere
    
    n, n_genes = parents.shape
    offspring = parents.copy()  # gonna copy, so the parents themselves are not changed



    for i in range(0, n - 1, 2):
        if np.random.rand() < pc:
            if whole_legs:
                point = 3 * np.random.randint(1, 8)
            else:
                point = np.random.randint(1, n_genes)
            offspring[i, :] = np.concatenate((parents[i, :point], parents[i + 1, point:]))
            offspring[i + 1, :] = np.concatenate((parents[i + 1, :point], parents[i, point:]))



    return offspring