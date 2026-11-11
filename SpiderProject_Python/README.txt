Hello, Dion here.
M33174 Spider Coursework

This is a Python implementation of the supplied MATLAB spider model, using
NumPy and Matplotlib.

This project implements Part 1 of the coursework. The genetic algorithm
evolves a population of 24-angle spider poses toward target foot positions
generated from a phase-shifted gait sequence.

The supplied MATLAB model is reproduced in Python for forward kinematics and
3D pose visualisation. The neural-network implementation required for Part 2
is not included in this part of the project.

SETUP (run once, inside this folder)
  python -m pip install -r requirements.txt

RUN THE GENETIC ALGORITHM
  python spider_ga.py
  This runs the GA for a 300-frame gait, saves spider_gait.npy, plots frame
  fitness and joint trajectories, and displays the final pose. Progress is
  printed for every frame and generation while it trains.

  Useful options:
    python spider_ga.py --frames 10 --seed 7 --quiet
    python spider_ga.py --frames 300 --output results\spider_gait.npy
    python spider_ga.py --frames 10 --seed 7 --quiet --no-plot

  The seed makes the optimisation reproducible. The output is a NumPy array
  with shape (number_of_frames, 24).

WHAT EACH FILE DOES
  forward_leg_kinematics2.py           Supplied model: positions along one leg
  plot_spider_pose.py                  Supplied model: 3D plot of one pose
  spider_ga.py                         Complete GA loop, gait, and plots
  get_feet.py                          Foot positions for one chromosome
  pose_fitness.py                      Scores one chromosome
  tournament_selection.py              Selection
  crossover.py                         Crossover
  mutate.py                            Mutation

DIFFERENCES FROM MATLAB
  - A chromosome is a 1D array of 24 values.
  - Random numbers differ between the two languages, so results from random tests
    will not match exactly.