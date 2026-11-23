# M33174 Spider Coursework

The `SpiderProject_Python` folder contains both parts of the coursework.

- Part 1 uses a genetic algorithm to generate a 300-frame spider gait,
  saved as [ga_training_gait.npy](SpiderProject_Python/ga_training_gait.npy).
- Part 2 trains a NumPy neural network on that gait. The saved weights are
  in [nn_model.npz](SpiderProject_Python/nn_model.npz).

See the [Python run instructions](SpiderProject_Python/README.txt) to
reproduce the gait, train the network, or export predictions from the saved
model. The [library comparison](SpiderProject_Python/library_comparison/README.md)
shows how the NumPy network compares with PyTorch.

The MATLAB files and older example outputs (`spider_gait.npy` and
`spider_nn_model.npz`) are in the repository root.

----------------------------------------------------

**DESIGN**
**Why we did it this way:** We evolved each frame as its own chromosome
(24 joint angles), since the brief uses a 1x24 vector and asks for about
300 of them for a full walk. Every frame starts from the last frame's best
pose so the legs don't jump around between frames. Crossover only cuts
between legs, so a leg's three angles always get passed on together. We went
with tournament selection because the fitness scores ended up really close
together (nearly all around 1), which makes roulette wheel pretty bad at
picking out the better ones.
