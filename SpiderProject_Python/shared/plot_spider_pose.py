#Plots a static 3D spider pose (Python version of the MATLAB file).

import matplotlib.pyplot as plt
import numpy as np

from shared.forward_leg_kinematics2 import forward_leg_kinematics2


def plot_spider_pose(angles, viewAZ=45, viewEL=45):
#    Plot 3D spider pose based on joint angles.
#
#    angles: 1x24 vector of joint angles in radians
#            [theta1_1, theta2_1, theta3_1, ..., theta1_8, theta2_8, theta3_8]
#    Legs are arranged in this configuration: L1 L2 L3 L4 R4 R3 R2 R1
#   
    angles = np.asarray(angles, dtype=float).ravel()

    # The Parameters
    n_legs = 8
    segment_lengths = [1.2, 0.7, 1.0]  # coxa, femur, tibia
    a, b = 1.5, 1.0  # ellipse axes for body (oval shape)

    # Base angles (L1 front-left to L4 rear-left, R4 rear-right to R1 front-right)
    base_angles = np.deg2rad([45, 75, 105, 135, -135, -105, -75, -45])

    # Leg labels
    leg_labels = ['L1', 'L2', 'L3', 'L4', 'R4', 'R3', 'R2', 'R1']

    # Validate input
    if angles.size != n_legs * 3:
        raise ValueError('Input angles must be a 1x24 vector (3 angles per leg for 8 legs).')

    # Setup figure
    fig = plt.figure(1)
    fig.clf()
    fig.patch.set_facecolor('w')
    ax = fig.add_subplot(projection='3d')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_zlim(-2, 2)
    ax.set_box_aspect((8, 8, 4))  # equal scale on all 3 axes
    # Matplotlib measures azimuth from +X, while MATLAB measures it from -Y
    ax.view_init(elev=viewEL, azim=viewAZ - 90)

    # Plot body (oval shape)
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(a * np.cos(t), b * np.sin(t), np.zeros_like(t), 'k-', linewidth=3)

    # Head marker (front of spider at +X)
    ax.plot([a + 0.2], [0], [0], 'r^', markersize=10)

    # Print joint angles for all legs
    print('--- Spider Pose ---')

    # Loop over legs
    for i in range(n_legs):
        # This leg's 3 angles
        theta1, theta2, theta3 = angles[3 * i:3 * i + 3]

        print(f'Leg {leg_labels[i]}: theta1 = {theta1:.3f} rad, '
              f'theta2 = {theta2:.3f} rad, theta3 = {theta3:.3f} rad')

        # Compute leg base position on body ellipse
        angle = base_angles[i]
        base_pos = np.array([a * np.cos(angle), b * np.sin(angle), 0.0])

        # Compute FK for this leg
        j1, j2, j3, j4 = forward_leg_kinematics2(
            base_pos, angle, [theta1, theta2, theta3], segment_lengths)

        # Plot leg segments
        ax.plot(*zip(j1, j2), 'k-', linewidth=2)
        ax.plot(*zip(j2, j3), 'b-', linewidth=2)
        ax.plot(*zip(j3, j4), 'r-', linewidth=2)
        ax.plot([j4[0]], [j4[1]], [j4[2]], 'ro', markersize=5)

        # Label leg
        offset = 0.2
        label_pos = base_pos + offset * np.array([np.cos(angle), np.sin(angle), 0.0])
        ax.text(label_pos[0], label_pos[1], label_pos[2] + 0.05, leg_labels[i],
                fontsize=12, fontweight='bold')

    return ax
