#This program works out where each foot is for a pose, which the fitness function needs.
import numpy as np

from shared.forward_leg_kinematics2 import forward_leg_kinematics2


def get_feet(angles):
    """Returns the [x y z] position of all 8 feet for one 1x24 chromosome.

    Row order matches the chromosome: L1 L2 L3 L4 R4 R3 R2 R1
    """
    segment_lengths = [1.2, 0.7, 1.0]  # coxa, femur, tibia
    a, b = 1.5, 1.0 #Where each leg is attached around the body, in the same order as the chromosomes. Left legs are positive angles, right legs are negative.
    base_angles = np.deg2rad([45, 75, 105, 135, -135, -105, -75, -45]) 

    feet = np.zeros((8, 3))
    for i in range(8):
        idx = 3 * i  # where this leg's genes are starting (count starts from 0)
        angle = base_angles[i]
        base_pos = [a * np.cos(angle), b * np.sin(angle), 0.0]
        _, _, _, j4 = forward_leg_kinematics2(
            base_pos, angle, angles[idx:idx + 3], segment_lengths)
        feet[i, :] = j4  # j4 is the foot
    return feet


def get_feet_batch(pop):
    """Find the feet for every chromosome in the population."""
    feet = np.empty((len(pop), 8, 3))
    base_angles = np.deg2rad([45, 75, 105, 135, -135, -105, -75, -45])
    elevation = np.deg2rad(30)

    # Go through the legs, working on every chromosome at once.
    for i, base_angle in enumerate(base_angles):
        idx = 3 * i  # where this leg's angles start
        direction = base_angle + pop[:, idx]
        femur_angle = elevation + pop[:, idx + 1]
        tibia_angle = femur_angle + pop[:, idx + 2]

        ##theta1 swings the leg around from where it's attached. Because left and right legs point opposite ways, the same theta1 moves left legs backwards and right legs forwards
        # Add up how far this leg reaches out from the body.
        reach = (1.2 * np.cos(elevation) + 0.7 * np.cos(femur_angle)
                 + np.cos(tibia_angle))
        feet[:, i, 0] = 1.5 * np.cos(base_angle) + reach * np.cos(direction)
        feet[:, i, 1] = np.sin(base_angle) + reach * np.sin(direction)
        feet[:, i, 2] = (1.2 * np.sin(elevation) + 0.7 * np.sin(femur_angle)
                         + np.sin(tibia_angle))

    return feet
