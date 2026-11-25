
"""NumPy neural network for predicting 24 spider joint angles from gait phase."""
## Part 2: the network learns the walk from our Part 1. You give it a point in the walk cycle (the phase) and it predicts all 24 joint angles for that moment.
# Everything is built in NumPy, with no machine learning libraries, so the training and backpropagation are written below.

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
## lb and ub are the joint limits from the GA, used here to scale the angles
from part1_ga.spider_ga import generate_gait_targets, lb, ub
from shared.plot_spider_pose import plot_spider_pose


class MLP:
    """A two-layer tanh network trained with mean squared error."""
# Layout: 2 inputs -> 32 hidden neurons (tanh) -> 24 outputs (one per angle)
# the Biases starts at 0
    def __init__(self, input_size=2, hidden_size=32, output_size=24, seed=7):
        rng = np.random.default_rng(seed)
        self.weights1 = rng.normal(0, np.sqrt(2 / input_size),
                                   (input_size, hidden_size))
        self.bias1 = np.zeros(hidden_size)
        self.weights2 = rng.normal(0, np.sqrt(2 / hidden_size),
                                   (hidden_size, output_size))
        self.bias2 = np.zeros(output_size)

    def predict(self, inputs):
        hidden = np.tanh(inputs @ self.weights1 + self.bias1)
        return hidden @ self.weights2 + self.bias2
        
# Full-batch gradient descent
    def train(self, inputs, targets, validation_inputs=None, validation_targets=None, epochs=3000, learning_rate=1.0):
        history = np.empty((epochs, 2))
        count = inputs.shape[0]
        for epoch in range(epochs):
            hidden = np.tanh(inputs @ self.weights1 + self.bias1)
            predictions = hidden @ self.weights2 + self.bias2
            error = predictions - targets
            history[epoch, 0] = np.mean(error ** 2)
            if validation_inputs is not None and validation_targets is not None:
                validation_error = (
                    self.predict(validation_inputs) - validation_targets
                )
                history[epoch, 1] = np.mean(validation_error ** 2)
            else:
                history[epoch, 1] = np.nan
                
# Backpropagation:
            output_gradient = 2 * error / (count * targets.shape[1])
            weights2_gradient = hidden.T @ output_gradient
            bias2_gradient = np.sum(output_gradient, axis=0)
            hidden_gradient = (
                output_gradient @ self.weights2.T * (1 - hidden ** 2)
            )
            weights1_gradient = inputs.T @ hidden_gradient
            bias1_gradient = np.sum(hidden_gradient, axis=0)
# Pass the error back to the hidden layer. (1 - hidden ** 2) is the derivative of tanh(above).
# Gradients for the first layer (below).
            self.weights2 -= learning_rate * weights2_gradient
            self.bias2 -= learning_rate * bias2_gradient
            self.weights1 -= learning_rate * weights1_gradient
            self.bias1 -= learning_rate * bias1_gradient
        return history

    #Save the trained weights so the model can be used again without retraining.
    def save(self, path):
        np.savez(
            path,
            weights1=self.weights1,
            bias1=self.bias1,
            weights2=self.weights2,
            bias2=self.bias2,
        )

## Turn each frame number into a point in the walk cycle (0 to 2pi).
def phase_inputs(frame_count):
    phase = np.linspace(0, 2 * np.pi, frame_count, endpoint=False)
    return np.column_stack((np.sin(phase), np.cos(phase)))


def main():
    parser = argparse.ArgumentParser(
        description='Train a neural network to predict spider joint angles.')
    parser.add_argument('--frames', type=int, default=300,
                        help='number of synthetic frames to use without --gait')
    parser.add_argument('--gait', type=Path,
                        help='train on a saved .npy gait')
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--model', default='spider_nn_model.npz')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError('--epochs must be at least 1.')

    if args.gait is None:
        if args.frames < 5:
            parser.error('--frames must be at least 5.')
        targets = generate_gait_targets(args.frames)
        # Check the file is the right shape before training on it
    else:
        targets = np.load(args.gait)
        if (not isinstance(targets, np.ndarray) or targets.ndim != 2
                or targets.shape[1] != 24 or len(targets) < 5):
            parser.error('--gait needs at least 5 frames with 24 angles each.')

    # use one phase input for each row of joint angles.
    frame_count = len(targets)
    inputs = phase_inputs(frame_count)

    # Split the frames: shuffle them, use 80% to train and keep 20% back to
    # check the network on frames it hasn't trained on. The seed makes the
    # shuffle the same every run.
    
    split = int(0.8 * frame_count)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(frame_count)
    train_indices = order[:split]
    validation_indices = order[split:]
    network = MLP(seed=args.seed)

    target_scale = ub - lb
    scaled_targets = 2 * (targets - lb) / target_scale - 1
    history = network.train(
        inputs[train_indices],
        scaled_targets[train_indices],
        inputs[validation_indices],
        scaled_targets[validation_indices],
        epochs=args.epochs,
    )

    scaled_predictions = network.predict(inputs)
    predictions = lb + (scaled_predictions + 1) * target_scale / 2
    predictions = np.clip(predictions, lb, ub)
    train_error = np.mean(
        (predictions[train_indices] - targets[train_indices]) ** 2
    )
    validation_error = np.mean(
        (predictions[validation_indices] - targets[validation_indices]) ** 2
    )

    # Calculate prediction errors for each of the 24 joints.
    joint_errors = np.mean(
        (predictions[validation_indices] - targets[validation_indices]) ** 2,
        axis=0
    )
    joint_mae = np.mean(
        np.abs(predictions[validation_indices] - targets[validation_indices]),
        axis=0
    )

    network.save(args.model)
    print(f'Model saved to {Path(args.model)}')
    print(f'Training mean squared error: {train_error:.8f}')
    print(f'Validation mean squared error: {validation_error:.8f}')

    print('\nIndividual joint prediction errors:')
    for i in range(24):
        print(
            f'Joint {i + 1:2d}: '
            f'MSE = {joint_errors[i]:.8f}, '
            f'MAE = {joint_mae[i]:.8f}'
        )

    print(f'\nAverage joint MSE: {np.mean(joint_errors):.8f}')
    print(f'Average joint MAE: {np.mean(joint_mae):.8f}')

    # Save training history for later analysis.
    np.save('spider_nn_training_history.npy', history)

    if not args.no_plot:
        # Training and validation loss.
        plt.figure()
        plt.plot(history[:, 0], label='training')
        plt.plot(history[:, 1], label='validation')
        plt.xlabel('Epoch')
        plt.ylabel('Mean squared error')
        plt.title('Neural-network training loss')
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Original first-joint comparison.
        plt.figure()
        plt.plot(targets[:, 0], label='target')
        plt.plot(predictions[:, 0], '--', label='prediction')
        plt.xlabel('Frame')
        plt.ylabel('First joint angle (rad)')
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Compare predictions across four different legs.
        plt.figure()

        selected_joints = [0, 6, 12, 18]

        for joint in selected_joints:
            plt.plot(
                targets[:, joint],
                label=f'Target joint {joint + 1}'
            )
            plt.plot(
                predictions[:, joint],
                '--',
                label=f'Predicted joint {joint + 1}'
            )

        plt.xlabel('Frame')
        plt.ylabel('Joint angle (rad)')
        plt.title('Predicted vs target joint angles')
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Display prediction error for all 24 joints.
        plt.figure()
        plt.bar(range(1, 25), joint_errors)
        plt.xlabel('Joint')
        plt.ylabel('Mean squared error')
        plt.title('Prediction error for each joint')
        plt.xticks(range(1, 25))
        plt.tight_layout()
        plt.show()

        # Display the final predicted spider pose.
        plot_spider_pose(predictions[-1], viewAZ=50, viewEL=30)
        plt.show()


if __name__ == '__main__':
    main()
