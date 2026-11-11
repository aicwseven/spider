#the forward kinematics for a spider leg

import numpy as np

VERTICAL = np.array([0.0, 0.0, 1.0])


def forward_leg_kinematics2(basePos, baseAngle, jointAngles, segmentLengths):
# Returns the positions of the 4 points along one leg: j1, j2, j3, j4.

#    basePos: [x, y, z] position of leg base on body
#   baseAngle: is the angle around body the ellipse where leg base is located (radians)
#   jointAngles: [theta1, theta2, theta3] i made joint angles for the leg in radians
#    segmentLengths: [coxa, femur, tibia] lengths of leg segments
    
    theta1, theta2, theta3 = jointAngles  # coxa(hip) pitch, femur pitch, tibia pitch

    # Legs
    L1, L2, L3 = segmentLengths  # coxa(hip), femur, tibia

    # Joint 1: leg base on the round spiders body
    j1 = np.asarray(basePos, dtype=float)

    # this gives the thighs a permanent upward pitch of 30 degrees,
    # so the legs are not flat on the ground, but angled up a bit. gonna make the spider more realistic.
    coxaElevation = np.deg2rad(30)

    # Horizontal direction of coxa in XY plane based on baseAngle + theta1
    coxa_horiz_dir = np.array([np.cos(baseAngle + theta1), np.sin(baseAngle + theta1), 0.0])

    # Rotation axis for pitch up: perpendicular to coxa horizontal direction in XY plane
    rot_axis = np.cross(coxa_horiz_dir, VERTICAL)

    # Rotate horizontal coxa direction upward
    coxa_dir = axis_angle_rotation_matrix(rot_axis, coxaElevation) @ coxa_horiz_dir

    # Joint 2 position: end of coxa segment
    j2 = j1 + L1 * coxa_dir

    # --- Femur rotation ---
    # Rotate femur around axis perpendicular to coxa_dir and the vertical axis
    femur_rot_axis = np.cross(coxa_dir, VERTICAL)
    femur_rot_axis = femur_rot_axis / np.linalg.norm(femur_rot_axis)
    femur_dir = rotate_vector(coxa_dir, femur_rot_axis, theta2)

    # Joint 3 position: end of femur segment
    j3 = j2 + L2 * femur_dir

    # --- Tibia rotation ---
    # Rotate tibia around axis perpendicular to femur_dir and the vertical axis
    tibia_rot_axis = np.cross(femur_dir, VERTICAL)
    tibia_rot_axis = tibia_rot_axis / np.linalg.norm(tibia_rot_axis)
    tibia_dir = rotate_vector(femur_dir, tibia_rot_axis, theta3)

    # Joint 4 position: end of tibia segment (foot)
    j4 = j3 + L3 * tibia_dir

    return j1, j2, j3, j4


def axis_angle_rotation_matrix(axis, angle):
    """Helper function: axis-angle rotation matrix."""
    x, y, z = axis / np.linalg.norm(axis)
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1 - c
    return np.array([
        [x*x*C + c,   x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, y*y*C + c,   y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, z*z*C + c],
    ])


def rotate_vector(v, axis, angle):
    """Helper function: rotate a vector around an axis by an angle."""
    return axis_angle_rotation_matrix(axis, angle) @ v
