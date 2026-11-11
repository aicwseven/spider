"""NumPy neural network for predicting 24 spider joint angles from gait phase."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from part1_ga.spider_ga import generate_gait_targets, lb, ub
from shared.plot_spider_pose import plot_spider_pose


class MLP:
    """A two-layer tanh network trained with mean squared error."""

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

    def train(self, inputs, targets, epochs=3000, learning_rate=0.01):
        history = np.empty(epochs)
        count = inputs.shape[0]
        for epoch in range(epochs):
            hidden = np.tanh(inputs @ self.weights1 + self.bias1)
            predictions = hidden @ self.weights2 + self.bias2
            error = predictions - targets
            history[epoch] = np.mean(error ** 2)

            output_gradient = 2 * error / count
            weights2_gradient = hidden.T @ output_gradient
            bias2_gradient = np.sum(output_gradient, axis=0)
            hidden_gradient = (
                output_gradient @ self.weights2.T * (1 - hidden ** 2)
            )
            weights1_gradient = inputs.T @ hidden_gradient
            bias1_gradient = np.sum(hidden_gradient, axis=0)

            self.weights2 -= learning_rate * weights2_gradient
            self.bias2 -= learning_rate * bias2_gradient
            self.weights1 -= learning_rate * weights1_gradient
            self.bias1 -= learning_rate * bias1_gradient
        return history

    def save(self, path):
        np.savez(
            path,
            weights1=self.weights1,
            bias1=self.bias1,
            weights2=self.weights2,
            bias2=self.bias2,
        )


def phase_inputs(frame_count):
    phase = np.linspace(0, 2 * np.pi, frame_count, endpoint=False)
    return np.column_stack((np.sin(phase), np.cos(phase)))


def main():
    parser = argparse.ArgumentParser(
        description='Train a neural network to predict spider joint angles.')
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--model', default='spider_nn_model.npz')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()

    targets = generate_gait_targets(args.frames)
    inputs = phase_inputs(args.frames)
    split = max(1, int(0.8 * args.frames))
    network = MLP(seed=args.seed)

    target_scale = ub - lb
    scaled_targets = 2 * (targets - lb) / target_scale - 1
    history = network.train(
        inputs[:split],
        scaled_targets[:split],
        epochs=args.epochs,
    )

    scaled_predictions = network.predict(inputs)
    predictions = lb + (scaled_predictions + 1) * target_scale / 2
    predictions = np.clip(predictions, lb, ub)
    test_error = np.mean((predictions[split:] - targets[split:]) ** 2)

    network.save(args.model)
    print(f'Model saved to {Path(args.model)}')
    print(f'Test mean squared error: {test_error:.8f}')

    if not args.no_plot:
        plt.plot(history)
        plt.xlabel('Epoch')
        plt.ylabel('Mean squared error')
        plt.title('Neural-network training loss')
        plt.tight_layout()
        plt.show()

        plt.plot(targets[:, 0], label='target')
        plt.plot(predictions[:, 0], '--', label='prediction')
        plt.xlabel('Frame')
        plt.ylabel('First joint angle (rad)')
        plt.legend()
        plt.tight_layout()
        plt.show()

        plot_spider_pose(predictions[-1], viewAZ=50, viewEL=30)
        plt.show()


if __name__ == '__main__':
    main()
