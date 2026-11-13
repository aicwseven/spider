Hello, Dion here.
M33174 Spider Coursework

This is a Python implementation of the supplied MATLAB spider model, using
NumPy and Matplotlib.

This project implements Part 1 of the coursework. The genetic algorithm
evolves a population of 24-angle spider poses toward target foot positions
generated from a phase-shifted gait sequence.

The supplied MATLAB model is reproduced in Python for forward kinematics and
3D pose visualisation. Part 2 is implemented in `spider_nn.py`. It uses a NumPy multilayer
perceptron with two phase inputs (sine and cosine) and 24 joint-angle outputs.
The targets are generated from the same phase-shifted gait definition used by
the GA. The network uses tanh hidden units, mean squared error, and
gradient-descent backpropagation. Samples are shuffled using the selected seed
before an 80/20 training-validation split, and both losses are reported.

SETUP (run once, inside this folder)
  python -m pip install -r requirements.txt

RUN THE GENETIC ALGORITHM
  python run_ga.py
  This runs the GA for a 300-frame gait, saves spider_gait.npy, plots frame
  fitness and joint trajectories, and displays the final pose. Progress is
  printed for every frame and generation while it trains.

  Useful options:
    python run_ga.py --frames 10 --seed 7 --quiet
    python run_ga.py --frames 300 --output results\spider_gait.npy
    python run_ga.py --frames 10 --seed 7 --quiet --no-plot

  The seed makes the optimisation reproducible. The output is a NumPy array
  with shape (number_of_frames, 24).

WHAT EACH FILE DOES
  part1_ga/                            Genetic Algorithm implementation
  part2_nn/                            Neural-network implementation
  shared/                              Kinematics and visualisation
  run_ga.py                            Part 1 entry point
  run_nn.py                            Part 2 entry point

RUN THE NEURAL NETWORK
  python run_nn.py
  This trains on a 300-frame gait, saves `spider_nn_model.npz`, reports test
  training and validation errors, and displays both loss curves, prediction,
  and predicted-pose plots. A large gap between the curves indicates possible
  overfitting.
  Use `--no-plot` for a non-interactive run.

DIFFERENCES FROM MATLAB
  - A chromosome is a 1D array of 24 values.
  - Random numbers differ between the two languages, so results from random tests
    will not match exactly.