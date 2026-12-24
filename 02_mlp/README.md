# Program 2 — Multilayer perceptron with backpropagation

Learning-reference implementation written with NumPy, not a high-level learning framework. Review the forward/backpropagation formulas and reproduce the results yourself before using this example for coursework.

## Run

```sh
python 02_mlp/main.py
# Optional: existing local Fashion-MNIST IDX folder and fewer epochs
python 02_mlp/main.py --data-dir /path/to/data --epochs 5
```

NumPy and Matplotlib are required. Default run downloads the four original compressed IDX files to `.cache/` when missing. This cache should not be committed to Git; its contents are not redistributed. Default training uses 10 epochs, fixed seeds, a 500/class training subset and a 100/class validation subset drawn without overlap from the official training set. A separate 200/class subset of the official test set is evaluated after selecting the best final validation initializer. Smaller data than the full dataset keeps CPU run time reasonable. The model is a 784→64 ReLU→10 softmax network, trained by mini-batch SGD; XOR separately uses tanh hidden units.

## Derivation

For each batch, compute the hidden preactivation, hidden activation, logits and normalized softmax class probabilities:

```text
Z1 = X @ W1 + b1
H = f(Z1)
Z2 = H @ W2 + b2
P = softmax(Z2)
L = -mean(log(P[range(N), labels]))

D2 = (P - Y_one_hot) / N
grad_W2 = H.T @ D2
D1 = (D2 @ W2.T) * f_prime(Z1)
grad_W1 = X.T @ D1
```

Bias gradients are the column sums of the corresponding deltas. The code compares every partial derivative of a tiny network using centered finite differences (tanh for a smooth derivative).

The single-layer perceptron solves AND but fails XOR, where classes are not linearly separable. A hidden layer learns the nonlinear boundary. For Fashion-MNIST, zero/random (small Gaussian), Xavier and He (Gaussian) initializers train under otherwise identical settings. With all-zero weights, hidden neurons stay identical; ReLU at zero blocks hidden gradients.

## Data and output

- [Fashion-MNIST official source](https://github.com/zalandoresearch/fashion-mnist), Zalando Research (MIT license). Original dataset: [Xiao, Rasul & Vollgraf, 2017](https://arxiv.org/abs/1708.07747).
- [Console output](outputs/output.txt)
- [XOR learning curve](outputs/xor_loss.png)
- [Initialization comparison](outputs/initialization_comparison.png)
- [Selected model's held-out confusion matrix](outputs/confusion_matrix.png)

These are results of a specific reproducible demonstration, not a claim of benchmark state of the art.
