import numpy as np

from part1_ga.crossover import crossover
from part1_ga.mutate import mutate
from part1_ga.roulette_wheel_selection import roulette_wheel_selection
from part1_ga.tournament_selection import tournament_selection
from shared.get_feet import get_feet, get_feet_batch
from shared.plot_spider_pose import plot_spider_pose

# GA parameters
n_pop = 50  # number of chromosomes in each population
n_gen = 100  # maximum number of generations

pc = 0.8  # probability of crossover
pm = 0.05  # probability of mutation per gene
sigma = 0.1  # standard deviation of Gaussian mutation
k = 3  # tournament size
w_smooth = 0.1  # smoothness penalty weight
carry_fraction = 0.05  # fraction of each new frame seeded from the last pose

whole_legs = True  # only allow crossover between legs

# Choose selection method: 'tournament' or 'roulette'
selection_method = 'tournament'
default_gait_frames = 300

# Angle limits for one leg: [theta1 theta2 theta3], repeated for all 8 legs.
lb = np.tile([-0.5, -1.2, -1.8], 8)  # the lowest allowed values
ub = np.tile([0.5, 0.6, 0.0], 8)     # the highest allowed values


def evaluate_population(pop, target_feet, prev_chrom):
    # Score how close each spider's feet are to the target.
    error = np.sum((get_feet_batch(pop) - target_feet) ** 2, axis=(1, 2))
    if prev_chrom is not None:
        # Also discourage big jumps from the last frame.
        error += w_smooth * np.sum((pop - prev_chrom) ** 2, axis=1)
    return 1 / (1 + error)


def select_parents(pop, fitness):
    if selection_method == 'tournament':
        return tournament_selection(pop, fitness, k)[0]
    if selection_method == 'roulette':
        return roulette_wheel_selection(pop, fitness)[0]
    raise ValueError(
        "selection_method must be either 'tournament' or 'roulette'."
    )


def run_ga(target_feet=None, prev_chrom=None, seed=None, verbose=False, initial_chrom=None):
    #Optimises one 24 angle spider pose and returns the results. If there isn't a target pose supplied then the midpoint of the joint limits is used a neutral reference pose.
    #The dictionary that gets returned contains the best chromosome, the fitness and its fitness history over each generation
    if n_pop < 2 or n_pop % 2:
        raise ValueError('n_pop must be an even number greater than 1.')
    if n_gen < 1:
        raise ValueError('n_gen must be at least 1.')
    if not 0 <= pc <= 1:
        raise ValueError('pc must be between 0 and 1.')
    if not 0 <= pm <= 1:
        raise ValueError('pm must be between 0 and 1.')
    if sigma < 0:
        raise ValueError('sigma must be non-negative.')
    if w_smooth < 0:
        raise ValueError('w_smooth must be non-negative.')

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
        if initial_chrom is not None:
            initial_chrom = np.asarray(initial_chrom, dtype=float).reshape(-1)
            if initial_chrom.size != 24:
                raise ValueError('initial_chrom must contain 24 joint angles.')
            if np.any(initial_chrom < lb) or np.any(initial_chrom > ub):
                raise ValueError('initial_chrom must be within joint limits.')

            carried_count = max(1, int(n_pop * carry_fraction))
            spread = 0.05 * (ub - lb)
            carried = initial_chrom + np.random.normal(
                0.0, spread, size=(carried_count, 24))
            carried = np.clip(carried, lb, ub)
            carried[0] = initial_chrom
            pop[:carried_count] = carried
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
            initial_chrom=previous,
        )
        gait[frame] = result['best_chrom']
        frame_fitness[frame] = result['best_fitness']
        previous = gait[frame]

        # Keep frame 1's fitness history for the fitness-over-generations plot.
        # Frame 1 starts from random poses, so it shows the GA improving.
        if frame == 0:
            first_best_history = result['best_fitness_history']
            first_average_history = result['average_fitness_history']
        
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
        'first_best_history': first_best_history,
        'first_average_history': first_average_history,
    }


if __name__ == '__main__':
    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(
        description='Optimise a 24-angle spider gait with a genetic algorithm.')
    parser.add_argument(
        '--frames', type=int, default=default_gait_frames,
        help='number of gait frames to optimise (default: 300)')
    parser.add_argument(
        '--seed', type=int, default=7,
        help='random seed for reproducible optimisation (default: 7)')
    parser.add_argument(
        '--quiet', action='store_true',
        help='suppress per-generation progress output')
    parser.add_argument(
        '--output', default='spider_gait.npy',
        help='path for the saved gait array (default: spider_gait.npy)')
    parser.add_argument(
        '--no-plot', action='store_true',
        help='save the gait without opening interactive plots')
    args = parser.parse_args()

    result = run_gait(
        n_frames=args.frames,
        seed=args.seed,
        verbose=not args.quiet,
    )
    np.save(args.output, result['gait'])
    print(f"Frames: {len(result['gait'])}")
    print(f"Mean fitness: {np.mean(result['fitness']):.6f}")

    if not args.no_plot:
        plt.plot(result['fitness'])
        plt.xlabel('Frame')
        plt.ylabel('Fitness')
        plt.title('Spider gait fitness')
        plt.tight_layout()
        plt.show()

         # Fitness over generations for frame 1
        plt.plot(result['first_best_history'], label='best')
        plt.plot(result['first_average_history'], label='average')
        plt.xlabel('Generation')
        plt.ylabel('Fitness')
        plt.title('Fitness over generations (frame 1)')
        plt.legend()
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
