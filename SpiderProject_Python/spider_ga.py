# Spider GA - chromosome = one pose, 24 joint angles in radians

import matplotlib.pyplot as plt
import numpy as np

from plot_spider_pose import plot_spider_pose

# GA parameters
n_pop = 50  # number of chromosomes in our population
n_gen = 100  # maximum number of generations

pc = 0.8  # probability of crossover
pm = 0.05  # probability of mutation per gene
sigma = 0.1  # standard deviation of Gaussian mutation
k = 3  # tournament size
w_smooth = 0.1  # smoothness penalty weight

whole_legs = True  # only allow crossover between legs

# Choose selection method: 'tournament' or 'roulette'
selection_method = 'tournament'


# Limits for one leg: [theta1 theta2 theta3], repeated for all 8 legs
lb = np.tile([-0.5, -1.2, -1.8], 8)  # the lowest allowed values
ub = np.tile([0.5, 0.6, 0.0], 8)     # the highest allowed values


if __name__ == '__main__':

    # Random starting population: each row is one chromosome
    pop = lb + np.random.rand(n_pop, 24) * (ub - lb)

    print(pop.shape)

    # Target foot positions (8 feet, each with x, y, z coordinates)
    target_feet = None

    # Previous chromosome for the smoothness penalty
    prev_chrom = None

    # Arrays to store fitness history
    best_fitness_history = np.zeros(n_gen)
    average_fitness_history = np.zeros(n_gen)

    # 1. Evaluate fitness of the initial population

    # 2. Select parents

    # 3. Apply crossover

    # 4. Apply mutation

    # 5. Preserve the best individual 

    # 6. Replace population

    # 7. Record best and average fitness
    

    # 8. Repeat for the specified number of generations

    # 9. Evaluate the final population

    # 10. Identify the best final chromosome

    plot_spider_pose(pop[0, :], viewAZ=50, viewEL=30)
    plt.show()
