# 04 — Hugging Face Hub, convolution, max pooling and CIFAR-10

**AI-assisted reference implementation for learning and review.** Run and understand the program and results before using them in a continuous evaluation.

## Concepts
- **Hub**: a versioned repository for datasets, models and documentation. A [dataset card](https://huggingface.co/datasets/uoft-cs/cifar10) describes the source, features, intended use, splits and limitations. A [model card](https://huggingface.co/docs/hub/model-cards) describes a model, training, evaluation, intended use and limitations. See [MODEL_CARD.md](MODEL_CARD.md).
- **Loading data:** use the official Hugging Face uoft-cs/cifar10 Parquet files, pinned at revision 0b2714987fa478483af9968de7c934580d0bb9a2. The loader selects balanced subsets of official 50,000 training images (disjoint train and validation) and 10,000 test images. Decode only the selected RGB images. HF card currently lists unknown license: download for the experiment; do not redistribute the images.
- **Convolution:** sum weights times local pixels at each location (technically cross-correlation); output size floor((N + 2P − K)/S) + 1. Padding 1 preserves dimensions with 3×3 stride 1; stride 2 reduces them.
- **Max pooling:** largest value in each window. We compare every NumPy convolution and 2×2 pooling with PyTorch results.
- **CNN:** convolution → ReLU → pooling stages learn local features; cross-entropy optimizes logits for ten classes. Normalize pixels to [-1,1].

## Run

From the repository root with Python, NumPy, Matplotlib, Pillow, PyArrow and PyTorch installed:

    python 04_cnn/program.py --operations-only
    python 04_cnn/program.py --cache ./data/cifar10 --train-size 2000 --val-size 500 --test-size 500 --epochs 5

The first run downloads approximately 144 MB; the dataset cache is local, not part of the repository. Class counts, operation arrays, shape checks, losses and measured held-out test accuracy are printed. Actual outputs are in results (JSON, operation and learning-curve plots, console log). This short CPU subset run illustrates the method, not a full CIFAR-10 benchmark. The random baseline is 10%.

## Sources
- [Official CIFAR-10 data and citation](https://www.cs.toronto.edu/~kriz/cifar.html). Cite Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (2009).
- [Official CIFAR-10 Hugging Face data](https://huggingface.co/datasets/uoft-cs/cifar10).
- [Hugging Face model card documentation](https://huggingface.co/docs/hub/model-cards).

### Verified run (CPU, seed 42)
| Check | Result |
|---|---|
| NumPy vs PyTorch operator agreement | 5/5 passed |
| Training / validation / held-out test samples | 2,000 / 500 / 500 |
| Epochs | 5 |
| Parameters | 49,050 |
| Final validation accuracy | 46.6% |
| Held-out test accuracy | 43.6% |
| Held-out test loss | 1.5652 |

See [console](results/console.txt), [metrics](results/metrics.json), [operations plot](results/operations.png) and [learning curves](results/learning_curves.png). Runtime and scores depend on execution environment and seed.
