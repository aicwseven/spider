import numpy as np

from shared.forward_leg_kinematics2 import forward_leg_kinematics2


def get_feet(angles):
    """Returns the [x y z] position of all 8 feet for one 1x24 chromosome.

    Row order matches the chromosome: L1 L2 L3 L4 R4 R3 R2 R1
    """
    segment_lengths = [1.2, 0.7, 1.0]  # coxa, femur, tibia
    a, b = 1.5, 1.0
    base_angles = np.deg2rad([45, 75, 105, 135, -135, -105, -75, -45])

    feet = np.zeros((8, 3))
    for i in range(8):
        idx = 3 * i  # where this leg's genes are starting (counts from 0)
        angle = base_angles[i]
        base_pos = [a * np.cos(angle), b * np.sin(angle), 0.0]
        _, _, _, j4 = forward_leg_kinematics2(
            base_pos, angle, angles[idx:idx + 3], segment_lengths)
        feet[i, :] = j4  # j4 is the foot
    return feet
