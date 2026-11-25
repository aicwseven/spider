
"""Export a complete predicted spider gait to a CSV file."""

# this program uses trained network (nn_model.npz) to make a full walk without
# retraining, works out where the feet end up, and saves it all to a CSV that can be open in Excel

import argparse
import csv
from pathlib import Path

import numpy as np

from part1_ga.spider_ga import lb, ub
from shared.forward_leg_kinematics2 import forward_leg_kinematics2


def phase_inputs(frame_count):
    """Generate the same gait phase inputs used during training."""
    phase = np.linspace(
        0, 2 * np.pi, frame_count, endpoint=False
    )
    inputs = np.column_stack((np.sin(phase), np.cos(phase)))
    return phase, inputs


def load_model(model_path):
    """Load the trained neural network weights."""
    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )
# allow_pickle=False means only plain number arrays are loaded
    with np.load(model_path, allow_pickle=False) as model:
        required = ["weights1", "bias1", "weights2", "bias2"]
## Make sure all four sets of weights and biases are in the file
        for key in required:
            if key not in model:
                raise ValueError(
                    f"Model file is missing '{key}'."
                )

        weights1 = model["weights1"]
        bias1 = model["bias1"]
        weights2 = model["weights2"]
        bias2 = model["bias2"]
        
    # Check the shapes fit our network (2 inputs in, 24 angles out), so a
    # wrong or broken file gives a clear error instead of nonsense angles
    
    
    if (
        weights1.ndim != 2
        or weights1.shape[0] != 2
        or bias1.shape != (weights1.shape[1],)
        or weights2.shape != (weights1.shape[1], 24)
        or bias2.shape != (24,)
    ):
        raise ValueError(
            "Model dimensions do not match the expected "
            "2-input, 32-hidden, 24-output network."
        )

    return weights1, bias1, weights2, bias2


def predict_angles(inputs, weights1, bias1, weights2, bias2):
    """Predict 24 scaled joint angles for every input frame."""
    hidden = np.tanh(inputs @ weights1 + bias1)
    predictions = hidden @ weights2 + bias2

    # Convert predictions from [-1, 1] back to radians.
    target_scale = np.asarray(ub) - np.asarray(lb)
    if np.any(~np.isfinite(target_scale)) or np.any(target_scale <= 0):
        raise ValueError("Invalid joint-angle limits in spider_ga.")

    predictions = lb + (predictions + 1) * target_scale / 2

    # Keep predicted angles within the original joint limits.
    predictions = np.clip(predictions, lb, ub)

    return predictions


def calculate_feet_batch(predictions):
    """Calculate all eight foot positions for every predicted frame."""
    segment_lengths = [1.2, 0.7, 1.0]

    # Same spider body dimensions and leg positions as the existing files.
    a, b = 1.5, 1.0

    base_angles = np.deg2rad(
        [45, 75, 105, 135, -135, -105, -75, -45]
    )

    feet = np.zeros((len(predictions), 8, 3))

    for frame_index, angles in enumerate(predictions):
        for leg_index, base_angle in enumerate(base_angles):

            idx = 3 * leg_index

            base_pos = [
                a * np.cos(base_angle),
                b * np.sin(base_angle),
                0.0
            ]

            joint_angles = angles[idx:idx + 3]

            _, _, _, foot = forward_leg_kinematics2(
                base_pos,
                base_angle,
                joint_angles,
                segment_lengths
            )

            feet[frame_index, leg_index] = foot

    return feet


def export_csv(output_path, phases, predictions, feet):
    """Export frame, joint-angle and foot-position data."""
    leg_labels = [
        "L1", "L2", "L3", "L4",
        "R4", "R3", "R2", "R1"
    ]

    joint_names = ["theta1", "theta2", "theta3"]
    columns = ["frame", "phase_rad"]

    # Add the 24 joint-angle columns.
    for leg in leg_labels:
        for joint in joint_names:
            columns.append(f"{leg}_{joint}")

    # Add the 24 foot-position columns.
    for leg in leg_labels:
        for axis in ["x", "y", "z"]:
            columns.append(f"{leg}_foot_{axis}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)
        writer.writerow(columns)

        for frame in range(len(predictions)):
            row = [
                frame,
                f"{phases[frame]:.8f}"
            ]

            row.extend(
                f"{angle:.8f}" for angle in predictions[frame]
            )

            row.extend(
                f"{coordinate:.8f}"
                for coordinate in feet[frame].flatten()
            )

            writer.writerow(row)

    print(f"Gait data exported to: {output_path}")
    print(f"Total frames exported: {len(predictions)}")
    print("Joint angles exported: 24 per frame")
    print("Foot positions exported: 8 per frame")


def main():
    parser = argparse.ArgumentParser(
        description="Export predicted spider gait data to CSV."
    )

    parser.add_argument(
        "--model",
        default="spider_nn_model.npz",
        help="Path to the trained neural network model."
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=300,
        help="Number of gait frames to generate."
    )

    parser.add_argument(
        "--output",
        default="spider_gait_predictions.csv",
        help="Name of the output CSV file."
    )

    args = parser.parse_args()

    if args.frames < 1:
        parser.error("--frames must be at least 1.")

    print("Loading trained neural network...")

    weights1, bias1, weights2, bias2 = load_model(args.model)

    print("Generating gait phase inputs...")

    phases, inputs = phase_inputs(args.frames)

    print("Predicting joint angles...")

    predictions = predict_angles(
        inputs,
        weights1,
        bias1,
        weights2,
        bias2
    )

    print("Calculating foot positions...")

    feet = calculate_feet_batch(predictions)

    print("Exporting gait data...")

    export_csv(
        args.output,
        phases,
        predictions,
        feet
    )

    print("Export completed successfully.")


if __name__ == "__main__":
    main()
