import numpy as np

from shared.get_feet import get_feet


def pose_fitness(chrom, target_feet, prev_chrom, w_smooth):
    #Provides a fitness score for one chromosome based on how close the feet are to the target position, with 0 being the worst and 1 being the best.
    #chrom is the set of the 24 joint angles being scored
    #target_feet is the 8x3 positions the feet should reach in this frame
    #prev_chrom is the set of the 24 joint angles from the previous frame
    #w_smooth is how strongly to penalise movement between frames
    
    chrom = np.asarray(chrom, dtype=float).reshape(-1)
    target_feet = np.asarray(target_feet, dtype=float)
    if chrom.size != 24:
        raise ValueError('chrom must contain 24 joint angles.')
    if target_feet.shape != (8, 3):
        raise ValueError('target_feet must have shape (8, 3).')
    if prev_chrom is not None:
        prev_chrom = np.asarray(prev_chrom, dtype=float).reshape(-1)
        if prev_chrom.size != 24:
            raise ValueError('prev_chrom must contain 24 joint angles.')

    feet = get_feet(chrom)
    foot_error = np.sum((feet - target_feet) ** 2)  # distance from targets
    change = 0.0 if prev_chrom is None else np.sum((chrom - prev_chrom) ** 2)

    return 1 / (1 + foot_error + w_smooth * change)
