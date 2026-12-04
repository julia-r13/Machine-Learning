# Learning Rate Sweep on MNIST

A PyTorch experiment on how the learning rate shapes neural network training.

I trained a small fully connected network (784 → 256 → 10) on MNIST with SGD, once for each learning rate from 0.001 to 10.0, and compared the final training loss of each run.

## Results

| Learning rate | Final loss |
|---|---|
| 0.001 | 1.077 |
| 0.01 | 0.441 |
| 0.03 | 0.215 |
| 0.1 | 0.149 |
| 0.25 | 0.012 |
| 0.3 | 0.114 |
| 0.35 | 0.049 |
| 1.0 | 0.824 |
| 3.0 | 2.311 |
| 10.0 | 2.381 |

Test accuracy at lr = 0.1: 96.3%

## Findings

- **Too small (below 0.1):** loss falls, but too slowly to finish in 2 epochs.
- **Sweet spot (0.25 to 0.35):** lowest loss. 0.25 reached 0.012 on this run.
- **Too large (1.0 and up):** training becomes unstable.
- **Divergence (3.0 and 10.0):** loss stays near 2.3, which is ln(10). That is the random-guessing baseline for 10 digits, so the network learned nothing.

Results come from single runs. Random weight initialization changes the exact numbers from run to run, so the 0.012 result may not repeat.

## Run it

```bash
pip install torch torchvision matplotlib
jupyter notebook learning_rate_sweep.ipynb
```

MNIST downloads automatically on the first run. It runs on a CPU in a few minutes.

## Author

Julia Dykes, B.S. Physics, University of Maryland
