# Spider GA - chromosome = one pose, 24 joint angles in radians

import matplotlib.pyplot as plt
import numpy as np

from plot_spider_pose import plot_spider_pose

n_pop = 50  # number of chromosomes in our population

# Limits for one leg: [theta1 theta2 theta3], repeated for all our 8 legs
lb = np.tile([-0.5, -1.2, -1.8], 8)  # the lowest allowed values
ub = np.tile([0.5, 0.6, 0.0], 8)     # the highest allowed values

if __name__ == '__main__':
    # Random starting population: each row is one chromosome
    pop = lb + np.random.rand(n_pop, 24) * (ub - lb)

    print(pop.shape)

    plot_spider_pose(pop[0, :], viewAZ=50, viewEL=30)
    plt.show()
