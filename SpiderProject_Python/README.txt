Hello, Dion here.
M33174 Spider Coursework

This is a conversion of the MATLAB code so far, using NumPy and Matplotlib.

The full GA loop has not been built yet, so nothing evolves yet.

SETUP (run once, inside this folder)
  python -m pip install -r requirements.txt

CHECK IT WORKS
  python test_against_matlab.py
  This compares the Python code ive written with results recorded from MATLAB. The last line
  should say "All checks passed." It also saves spider_test_plot.png.

SEE A RANDOM SPIDER
  python spider_ga.py
  This prints (50, 24) and its going to open a plot of our spider but with random leg angles.

WHAT EACH FILE DOES
  forward_leg_kinematics2.py           Supplied model: positions along one leg
  plot_spider_pose.py                  Supplied model: 3D plot of one pose
  spider_ga.py                         Gene limits and random starting population
  get_feet.py                          Foot positions for one chromosome
  pose_fitness.py                      Scores one chromosome
  tournament_selection.py              Selection
  crossover.py                         Crossover
  mutate.py                            Mutation

DIFFERENCES FROM MATLAB
  - A chromosome is a 1D array of 24 values.
  - Random numbers differ between the two languages, so results from random tests
    will not match exactly.