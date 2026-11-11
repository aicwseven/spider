import numpy as np

from crossover import crossover
from get_feet import get_feet
from mutate import mutate
from plot_spider_pose import plot_spider_pose
from pose_fitness import pose_fitness
from roulette_wheel_selection import roulette_wheel_selection
from tournament_selection import tournament_selection

# GA parameters
n_pop = 50  # number of chromosomes in each population
n_gen = 100  # maximum number of generations

pc = 0.8  # probability of crossover
pm = 0.05  # probability of mutation per gene
sigma = 0.1  # standard deviation of Gaussian mutation
k = 3  # tournament size
w_smooth = 0.1  # smoothness penalty weight

whole_legs = True  # only allow crossover between legs

# Choose selection method: 'tournament' or 'roulette'
selection_method = 'tournament'

# Angle limits for one leg: [theta1 theta2 theta3], repeated for all 8 legs.
lb = np.tile([-0.5, -1.2, -1.8], 8)  # the lowest allowed values
ub = np.tile([0.5, 0.6, 0.0], 8)     # the highest allowed values


def evaluate_population(pop, target_feet, prev_chrom):
    return np.array([
        pose_fitness(chrom, target_feet, prev_chrom, w_smooth)
        for chrom in pop
    ])


def select_parents(pop, fitness):
    if selection_method == 'tournament':
        return tournament_selection(pop, fitness, k)[0]
    if selection_method == 'roulette':
        return roulette_wheel_selection(pop, fitness)[0]
    raise ValueError(
        "selection_method must be either 'tournament' or 'roulette'."
    )


def run_ga(target_feet=None, prev_chrom=None, seed=None):
    #Optimises one 24 angle spider pose and returns the results. If there isn't a target pose supplied then the midpoint of the joint limits is used a neutral reference pose.
    #The dictionary that gets returned contains the best chromosome, the fitness and its fitness history over each generation
    rng_state = np.random.get_state()
    if seed is not None:
        np.random.seed(seed)

    try:
        reference_chrom = (lb + ub) / 2
        if target_feet is None:
            target_feet = get_feet(reference_chrom)
        target_feet = np.asarray(target_feet, dtype=float)
        if target_feet.shape != (8, 3):
            raise ValueError('target_feet must have shape (8, 3).')

        pop = lb + np.random.rand(n_pop, 24) * (ub - lb)
        best_fitness_history = np.zeros(n_gen)
        average_fitness_history = np.zeros(n_gen)
        best_chrom = None
        best_fitness = -np.inf

        for generation in range(n_gen):
            fitness = evaluate_population(pop, target_feet, prev_chrom)
            generation_best = int(np.argmax(fitness))

            if fitness[generation_best] > best_fitness:
                best_fitness = fitness[generation_best]
                best_chrom = pop[generation_best].copy()

            best_fitness_history[generation] = fitness[generation_best]
            average_fitness_history[generation] = np.mean(fitness)

            if best_fitness >= 1.0 - 1e-10:
                best_fitness_history[generation:] = best_fitness
                average_fitness_history[generation:] = np.mean(fitness)
                break

            parents = select_parents(pop, fitness)
            offspring = crossover(parents, pc, whole_legs)
            offspring = mutate(offspring, pm, sigma, lb, ub)

            elite = pop[generation_best].copy()
            offspring_fitness = evaluate_population(
                offspring, target_feet, prev_chrom)
            offspring[int(np.argmin(offspring_fitness))] = elite
            pop = offspring

        return {
            'best_chrom': best_chrom,
            'best_fitness': best_fitness,
            'best_fitness_history': best_fitness_history,
            'average_fitness_history': average_fitness_history,
            'target_feet': target_feet,
            'generations_run': generation + 1,
        }
    finally:
        np.random.set_state(rng_state)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    result = run_ga(seed=7)
    print(f"Best fitness: {result['best_fitness']:.6f}")
    print(f"Generations: {result['generations_run']}")

    plt.plot(result['best_fitness_history'], label='Best')
    plt.plot(result['average_fitness_history'], label='Average')
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.title('Spider GA fitness')
    plt.legend()
    plt.tight_layout()
    plt.show()

    plot_spider_pose(result['best_chrom'], viewAZ=50, viewEL=30)
    plt.show()
