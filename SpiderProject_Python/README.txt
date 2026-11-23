M33174 Spider Coursework

This is a Python implementation of the supplied MATLAB spider model, using
NumPy and Matplotlib.

SETUP
Run these commands from the SpiderProject_Python folder.
  python -m pip install -r requirements.txt

PART 1: GENERATE THE GA GAIT
  python run_ga.py --frames 300 --seed 7 --quiet --no-plot --output spider_gait.npy

Each of the 300 rows has 24 angles in radians, with three angles per leg in the order L1, L2, L3, L4, R4, R3, R2, R1.

The GA scores how closely the feet match the target for each frame and
penalises large changes from the previous frame. It uses tournament
selection, crossover at leg boundaries to keep each leg's three angles
together, and Gaussian mutation within the joint limits.

Omit --quiet to see best and average fitness at each generation. Omit
--no-plot to see frame fitness, the first leg's angles, and the final pose.
The submitted run's mean frame fitness was 0.998318. This score reflects
both foot placement error and changes between frames.

PART 2: TRAIN THE NUMPY NETWORK
  python run_nn.py --gait ga_training_gait.npy --epochs 40000 --seed 7 --model spider_nn_model.npz --no-plot

The inputs are the sine and cosine of gait phase, which wrap smoothly
around the cycle. The network has 32 tanh hidden units and 24 linear
outputs, one for each joint angle. The GA angles are scaled to [-1, 1]
using the joint limits. We train with mean squared error and full-batch
gradient descent, computing the gradients in NumPy. The learning rate is
1.0, the best value among the rates we tried.

The seed determines the starting weights and the shuffled 80/20
training and validation split. The submitted model's validation MSE was
0.00011242 rad² and its validation MAE was 0.00697 rad (about 0.40 degrees).
The validation frames are from the same gait cycle, so this measures
prediction at held-out phases of that cycle.

EXPORT PREDICTIONS FROM THE SAVED MODEL
  python -m shared.spider_gait_export --model nn_model.npz --frames 300 --output nn_gait.csv

This uses the submitted model without retraining. Each CSV row contains
the frame index, phase, 24 joint angles, and 3D positions of the eight feet.

FOLDERS
  part1_ga/             Genetic algorithm
  part2_nn/             NumPy neural network
  shared/               Kinematics, plotting, and CSV export
  library_comparison/   Optional PyTorch comparison (see README)
