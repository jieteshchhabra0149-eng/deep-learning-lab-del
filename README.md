# Deep Learning Engineering Lab (DEL)

Ten **AI-assisted learning/reference implementations** with reproducible code, explanations, numerical checks, and real measured outputs for individual review. This private repository is not a claim of independent student authorship. Re-run and understand each experiment; make and document your own design decisions for items 6, 9 and 10, and check the instructor's academic-integrity and submission rules before using it in an assessment.

## Experiment index and actual results

| # | Lab | Recorded CPU verification |
|---:|---|---|
| 1 | [Artificial neuron and activation functions](01_neuron/) | Sigmoid, Tanh, ReLU, Leaky ReLU, GELU, SiLU; six gradient checks passed; activation and gradient-flow plots |
| 2 | [Perceptron and NumPy MLP](02_mlp/) | XOR perceptron 50%, MLP 100%; gradient error < 9e-12; Fashion-MNIST He-init test accuracy 59.05% |
| 3 | [Gradient descent, optimizers and regularization](03_training/) | 15 real MLP training comparisons; Nesterov constant 78.5% test accuracy; finite-difference checks passed |
| 4 | [Hugging Face Hub, NumPy convolution / pooling, CNN](04_cnn/) | 5 operator checks passed; basic CIFAR-10 CNN 43.6% test accuracy |
| 5 | [Residual CNN, transfer learning, Grad-CAM](05_residual_transfer/) | Plain 27.33%, residual 34% on same split; frozen SqueezeNet 65%, partial fine-tuning 65.5% on smaller shared split |
| 6 | [AG News multi-kernel CNN](06_text_cnn/) | Mean-pool 65.83%, CNN 64.17%, gated example 66.67%; spelling robustness ablation and tests |
| 7 | [NumPy RNN, BPTT, spoken digits](07_numpy_rnn/) | Max gradient error < 1e-11, 84.4% held-out speaker classification using locally derived MFCCs |
| 8 | [SimpleRNN, LSTM, GRU and gradient clipping](08_recurrent_models/) | Memory task 100% all three; sentiment test accuracy 62.5% single and stacked GRU, 61.2% bidirectional; padding mask checks |
| 9 | [Learned attention pooling using Fashion-MNIST patches](09_attention_rnn/) | GRU baseline 64.67%, raster attention 56%, illustrative serpentine attention 65.17% |
| 10 | [Transformer encoder and CNN baseline](10_transformer/) | CNN 73.5%, sinusoidal Transformer 66%, illustrative learned positions 68.5%; actual macro-F1, parameters, time; GPU memory N/A on CPU |

These are small, seeded experiments. They do not establish that a model is generally superior. The recorded output files reflect actual runs, not expected or fabricated results. Each folder contains code, explanation, output files, and dataset attribution. Datasets and weights are downloaded locally when needed; they are excluded from Git.

## Run locally

Use Python 3.11 or 3.12. Clone this repository in your own GitHub account, then:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
# Optional: install the CPU torch and torchvision wheels first to avoid a large CUDA install
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run_lab.py 1
python run_lab.py 2
# Or choose any number 1–10, or run all sequentially:
python run_lab.py all
```

`python run_lab.py all --dry-run` lists the exact commands. Outputs from re-runs go to ignored `reruns/01` to `reruns/10` so the recorded results remain unchanged. Initial data downloads require internet and several hundred MB of disk. Lab 5 needs pretrained SqueezeNet weights, and longer training may take a few minutes on CPU. Refer to individual READMEs for alternate flags and deeper explanations. Experiments ran on CPU with Python 3.12, NumPy, SciPy, Matplotlib, PyTorch 2.16.0+cpu and TorchVision 0.29.2+cpu (as applicable). Exact timings and scores vary by computer.

## Before the continuous evaluation

- Understand the implementation and explain the equations, inputs, train/validation/test methodology, and actual output of every script.
- Items 6, 9 and 10 explicitly ask for student-designed extensions. The included illustrative extensions are AI-assisted examples, not the student's own design. Choose or modify a design, state your own hypothesis, run the appropriate ablation yourself, and document the result. See [Design and viva worksheet](DESIGN_AND_VIVA.md).
- Item 7 uses real FSDD recordings converted to MFCCs because the course's prepared feature files were not supplied. Replace the dataset if the instructor requires a specific file.
- Item 10's GPU memory field is `null` / N/A on the verified CPU run; the script records actual peak CUDA memory when run on CUDA with `--device cuda`. Do not invent a GPU metric.
- This is a private review repository. If the instructor needs access, share it through GitHub access settings or follow the instructor's repository visibility requirements. No Classroom submission was made.
