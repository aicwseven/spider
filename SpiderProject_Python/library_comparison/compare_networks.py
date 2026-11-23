"""Compare the project MLP with the same network built in PyTorch."""

import argparse
import time

import numpy as np
import torch
from torch import nn

from part1_ga.spider_ga import lb, ub
from part2_nn.spider_nn import MLP, phase_inputs


def report(name, predictions, targets, validation_indices, elapsed):
    angles = lb + (predictions + 1) * (ub - lb) / 2
    angles = np.clip(angles, lb, ub)
    mae = np.mean(np.abs(angles[validation_indices] - targets[validation_indices]))
    print(f'{name} validation MAE: {mae:.8f} radians')
    print(f'{name} training time: {elapsed:.2f} seconds')


def main():
    parser = argparse.ArgumentParser(
        description='Compare the NumPy and PyTorch spider networks.')
    parser.add_argument('--gait', required=True)
    parser.add_argument('--epochs', type=int, default=40000)
    args = parser.parse_args()

    targets = np.load(args.gait)
    inputs = phase_inputs(len(targets))
    scaled_targets = 2 * (targets - lb) / (ub - lb) - 1

    # both networks get the same frames to learn from and check against.
    order = np.random.default_rng(7).permutation(len(targets))
    split = int(0.8 * len(targets))
    train_indices = order[:split]
    validation_indices = order[split:]

    numpy_model = MLP(seed=7)
    # start from the same weights
    torch_model = nn.Sequential(
        nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 24)
    ).double()
    with torch.no_grad():
        torch_model[0].weight.copy_(torch.from_numpy(numpy_model.weights1.T.copy()))
        torch_model[0].bias.copy_(torch.from_numpy(numpy_model.bias1.copy()))
        torch_model[2].weight.copy_(torch.from_numpy(numpy_model.weights2.T.copy()))
        torch_model[2].bias.copy_(torch.from_numpy(numpy_model.bias2.copy()))

    numpy_start = time.perf_counter()
    numpy_model.train(
        inputs[train_indices], scaled_targets[train_indices],
        epochs=args.epochs,
    )
    numpy_time = time.perf_counter() - numpy_start
    report('NumPy', numpy_model.predict(inputs), targets,
           validation_indices, numpy_time)

    torch.set_num_threads(1)
    torch_inputs = torch.from_numpy(inputs)
    torch_targets = torch.from_numpy(scaled_targets)
    torch_train_indices = torch.from_numpy(train_indices)
    optimizer = torch.optim.SGD(torch_model.parameters(), lr=1.0)
    loss_function = nn.MSELoss()

    torch_start = time.perf_counter()
    for _ in range(args.epochs):
        optimizer.zero_grad()
        loss = loss_function(
            torch_model(torch_inputs[torch_train_indices]),
            torch_targets[torch_train_indices],
        )
        loss.backward()
        optimizer.step()

    torch_time = time.perf_counter() - torch_start
    with torch.no_grad():
        predictions = torch_model(torch_inputs).numpy()
    report('PyTorch', predictions, targets, validation_indices, torch_time)


if __name__ == '__main__':
    main()
