# Program 1 — Basic neuron and activations

**Learning-reference implementation** for studying a configurable artificial neuron, activation derivatives and their influence on gradient flow. Review and reproduce the experiments before submitting your own lab work.

## Run

From the repository root:

```sh
python 01_neuron/main.py
python 01_neuron/main.py --inputs 1 -2 .5 --weights .4 -.3 .2 --bias -.2 --activation gelu
```

Requires NumPy, SciPy and Matplotlib. Default output directory is `01_neuron/outputs`. Use `--output-dir` to change it.

The neuron computes `z = w.T @ x + b`, then `y = f(z)`; the input gradient is `f'(z) * w`. This example includes sigmoid, tanh, ReLU, leaky ReLU (negative slope 0.01), exact GELU and SiLU with analytic derivatives. ReLU uses a chosen derivative of 0 at zero; leaky ReLU uses the right derivative at zero. Numerical derivative checks avoid their non-differentiability at zero.

## Results

- [Console output](outputs/output.txt)
- [Activation/derivative plots](outputs/activations.png)
- [Gradient-flow experiment](outputs/gradient_flow.png)

The gradient-flow experiment repeatedly composes a scalar activation with a fixed weight of 1.1 and zero bias; the chain rule multiplies the local derivatives. This isolates the activation effect (it is not a trained deep network). Sigmoid and tanh can saturate; ReLU can block all gradients for negative inputs; leaky ReLU permits small negative-side gradients. GELU and SiLU are smooth non-monotonic activations. The printed values are the actual gradients; the log plot floors zeros at `1e-30` for display.
