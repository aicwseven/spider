import numpy as np

from get_feet import get_feet


def pose_fitness(chrom, target_feet, prev_chrom, w_smooth):
    """Scores one chromosome. Higher is better, and 1 is the best possible.

    chrom: 1x24 joint angles being scored
    target_feet: 8x3 positions the feet should reach in this frame
    prev_chrom: 1x24 answer from the previous frame
    w_smooth: how strongly to penalise movement between frames
    """
    feet = get_feet(chrom)
    foot_error = np.sum((feet - target_feet) ** 2)  # distance from targets
    change = np.sum((chrom - prev_chrom) ** 2)      # movement since last frame

    return 1 / (1 + foot_error + w_smooth * change)
