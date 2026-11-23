# NumPy and PyTorch comparison

This compares the project's NumPy network with the same network in
PyTorch.

Both networks have 2 phase inputs, 32 tanh hidden units, and 24 joint-angle outputs. Starting from the same weights lets us compare their validation error and training time.

Install the project requirements and PyTorch, then run from the
`SpiderProject_Python` folder:

```text
python -m pip install -r requirements.txt
python -m pip install torch
python -m library_comparison.compare_networks --gait ga_training_gait.npy
```

## Results

Ran on Windows with one thread:
| Network | Validation MAE | Training time |
|---|---:|---:|
| NumPy | 0.00697170 radians | 5.59 seconds |
| PyTorch | 0.00697170 radians | 19.63 seconds |
