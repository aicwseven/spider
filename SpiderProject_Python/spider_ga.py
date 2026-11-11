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
default_gait_frames = 300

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


def run_ga(target_feet=None, prev_chrom=None, seed=None, verbose=False):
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

            if verbose:
                print(
                    f"  Generation {generation + 1:3d}/{n_gen}: "
                    f"best={best_fitness:.6f}, "
                    f"average={average_fitness_history[generation]:.6f}",
                    flush=True,
                )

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


def generate_gait_targets(n_frames=default_gait_frames):
    #Generates a smooth gait sequence of target joint angles
    
    if n_frames < 1:
        raise ValueError('n_frames must be at least 1.')

    neutral = (lb + ub) / 2
    phase = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    targets = np.tile(neutral, (n_frames, 1))

    for leg in range(8):
        leg_phase = phase + (leg % 2) * np.pi
        start = 3 * leg
        targets[:, start] += 0.18 * np.sin(leg_phase)
        targets[:, start + 1] += 0.20 * np.sin(leg_phase)
        targets[:, start + 2] += 0.25 * np.sin(leg_phase)

    return np.clip(targets, lb, ub)


def run_gait(n_frames=default_gait_frames, seed=None, verbose=False):
    #Optimises one chromosome per frame and carries the pose continuity forward
    target_chroms = generate_gait_targets(n_frames)
    gait = np.empty((n_frames, 24))
    frame_fitness = np.empty(n_frames)
    previous = None

    for frame, target_chrom in enumerate(target_chroms):
        if verbose:
            print(
                f"\nFrame {frame + 1}/{n_frames}: starting optimisation",
                flush=True,
            )
        frame_seed = None if seed is None else seed + frame
        result = run_ga(
            target_feet=get_feet(target_chrom),
            prev_chrom=previous,
            seed=frame_seed,
            verbose=verbose,
        )
        gait[frame] = result['best_chrom']
        frame_fitness[frame] = result['best_fitness']
        previous = gait[frame]
        if verbose:
            print(
                f"Frame {frame + 1}/{n_frames} complete: "
                f"fitness={frame_fitness[frame]:.6f}",
                flush=True,
            )

    return {
        'gait': gait,
        'target_chroms': target_chroms,
        'fitness': frame_fitness,
    }


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    result = run_gait(seed=7, verbose=True)
    np.save('spider_gait.npy', result['gait'])
    print(f"Frames: {len(result['gait'])}")
    print(f"Mean fitness: {np.mean(result['fitness']):.6f}")

    plt.plot(result['fitness'])
    plt.xlabel('Frame')
    plt.ylabel('Fitness')
    plt.title('Spider gait fitness')
    plt.tight_layout()
    plt.show()

    plt.plot(result['gait'][:, :3])
    plt.xlabel('Frame')
    plt.ylabel('Joint angle (rad)')
    plt.title('First leg joint trajectories')
    plt.legend(('theta1', 'theta2', 'theta3'))
    plt.tight_layout()
    plt.show()

    plot_spider_pose(result['gait'][-1], viewAZ=50, viewEL=30)
    plt.show()
