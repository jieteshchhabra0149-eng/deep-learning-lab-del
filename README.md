# Deep Learning Engineering Lab (DEL) — Learning Reference

AI-assisted reference implementations and actual experiment outputs for the ten lab exercises. **This is a work-in-progress private review repository**, not a claim of independent student authorship. Read each program's explanation, reproduce the experiment yourself and make your own design decisions for experiments 6, 9 and 10 before sharing for assessment. The instructor's submission and academic-integrity requirements take precedence.

## Verified programs

| No. | Program | Status |
|---:|---|---|
| 1 | [Artificial neuron and activation functions](01_neuron/) | Executed; six derivative checks and plots |
| 2 | [Perceptron, NumPy MLP, XOR and Fashion-MNIST](02_mlp/) | Executed; actual outputs |
| 3 | [Optimization, regularization and residual MLP](03_training/) | Executed on real Fashion-MNIST |
| 7 | [NumPy RNN, BPTT and spoken digits](07_numpy_rnn/) | Executed using real spoken digit recordings |

Other programs are being tested and will be added after verification. Every lab folder has a runnable script, README, and captured outputs. Datasets, caches and pretrained weights are downloaded from the documented sources at runtime, not committed.

Quick start: Python 3.12, install NumPy, SciPy, Matplotlib, scikit-learn. Follow the per-program READMEs for exact commands. Experiment results reflect the documented small CPU subsets, seeds and settings; different environments may vary.
