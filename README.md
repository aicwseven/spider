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

**Why one chromosome per frame**
    The brief describes a pose as a 1x24 vector and asks for a gait of about
    300 of them, so we evolve each frame as its own chromosome and run the GA
    once per frame. We looked at three other options first:
      - The whole walk in one chromosome (300 x 24 = 7,200 genes). Far too
        many to search, and likely to come out jerky.
      - Keyframes (about 6 poses, with the frames in between filled in).
        Fewer genes, but further from the 1x24 format in the brief.
      - Sine waves for each joint (72 genes). Smooth, but hard to keep a foot
        planted on the ground.
    One chromosome per frame was the closest match to the brief. The downside
    is that we design the walking pattern (the foot targets for each frame)
    ourselves, and the GA finds the joint angles that reach them.

  Joint limits (the same for every leg)
    theta1  -0.5 to 0.5   The legs are attached about 0.52 rad apart, so this
                          stops a leg swinging much past where its neighbour
                          is attached.
    theta2  -1.2 to 0.6   Includes the standing pose (-0.7). We found that
                          past pi/3 the femur goes past vertical and the
                          tibia suddenly flips to the other side, so we kept
                          well under that.
    theta3  -1.8 to 0.0   Includes the standing pose (-1.1), and only lets
                          the tibia bend downwards.
    Mutation clips any gene that goes outside these limits back inside them.

  **Keeping the walk smooth**
    Running the GA separately for each frame could make the legs jump
    between frames. To stop that, each frame's population is seeded with the
    previous frame's best pose, and the fitness has a penalty for large
    changes in angle since the previous frame.

  **How the encoding shaped crossover**
    Each leg's three angles only make sense together, so crossover only cuts
    between legs (every 3 genes). A child gets whole legs from each parent
    instead of, say, one parent's femur with the other parent's tibia.

  **Things we found while testing the model**
    - Mirror effect: the same theta1 swings the left legs backwards and the
      right legs forwards, because the two sides face opposite ways. A walk
      has to account for this.
    - Standing pose: [0, -0.7, -1.1] on every leg puts all the feet at about
      z = -0.48, below the body. This is a sensible starting point for the
      walk.
