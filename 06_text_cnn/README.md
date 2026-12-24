# 06 · Multi-kernel Text CNN on AG News

**Objective:** classify news stories into World, Sports, Business and Sci/Tech; compare a mean-pooled embedding baseline with a multi-kernel 1D CNN and perform an ablation of a reference extension.

This is an **AI-assisted reference implementation for learning and review**. The assignment asks for a student-designed extension: the example options below are not evidence that the student designed an extension independently. Before assessment, select your own design or modify the idea, run it, and explain the design decisions and evidence in your own words.

## Run

From the repository root:

```bash
python -m pip install torch matplotlib
python 06_text_cnn/experiment.py
# Example: run the gated variant only (plus baseline models)
python 06_text_cnn/experiment.py --extension gated
# Example: run spelling robustness (plus baseline models)
python 06_text_cnn/experiment.py --extension spelling
# Larger CPU experiment
python 06_text_cnn/experiment.py --train-prefix 0 --train 12000 --val 1600 --test 1600 --epochs 8
```

To reproduce the smaller recorded experiment, run:

```bash
python 06_text_cnn/experiment.py --train 2400 --val 480 --test 480 --epochs 3
```

The script downloads the original AG News CSV split into a local `.data/` cache on first run. Alternatively pass `--cache /path/to/data` containing `train.csv` and `test.csv`. Default CPU-only run: stratify 4,000 train and 800 validation from the complete official training CSV; 800 from the official held-out test, seed 42, 4 epochs. An optional `--train-prefix 12000` limits candidate training rows before sampling. Results: `outputs/metrics.json` (full metrics, loss history, confusion matrices and parameters) and `outputs/accuracy.png` (accuracy bars). A comparable fixed-split test is used for each model. Training time is machine-dependent.

## Dataset and preprocessing

- [AG News benchmark information](https://huggingface.co/datasets/fancyzhx/ag_news); [Zhang, Zhao and LeCun (2015)](https://arxiv.org/abs/1509.01626).
- CSV files are obtained from the [public AG News CSV mirror](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv). News source content is not redistributed in this repository. Verified downloaded row counts were 120,000 training and 7,600 test. SHA-256: train `76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e`; test `521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699`.
- Use labels 1–4 shifted to 0–3, concatenate title and description, lowercase and tokenize alphanumeric words.
- Stratify by class. Select the train/validation sample from the original training file (non-overlapping rows); choose the final test sample exclusively from the publisher's separate test file. Token vocabulary is fitted only on training text, with PAD=0 and UNK=1; all models use the same vocabulary, max length and split.
- The limited subset and few CPU training epochs do **not** claim state-of-the-art accuracy.

## Models and learning

1. Mean pooling: each document becomes the mean of its non-padding learned word embeddings. A linear classifier maps it to four logits. This baseline does not use word order.
2. Multi-kernel CNN: 48-dimensional embeddings feed parallel 1D convolutions with kernel sizes 3, 5, 7, each producing 32 feature maps. ReLU, masked temporal max pooling, concatenate 96 features, dropout and linear classification. Different kernels detect patterns spanning different numbers of tokens.
3. Illustrative gated extension: each convolution output is multiplied by a learned sigmoid gate. Run the plain CNN versus gated CNN on the same train/validation/test split; this ablation removes the gating branches and keeps the rest of the architecture identical. The gated model has more parameters; comparisons should acknowledge this.
4. Illustrative robustness extension: swap adjacent inner characters in selected words as fixed training noise (default 12% probability for eligible words); compare the original CNN trained on clean text versus the same architecture trained on corrupted text, evaluated on both the **same clean test** and the **same deterministically corrupted test**. This can hurt clean accuracy because corrupted words map to UNK; report what actually happened, not the hoped-for result.

All models use the same CPU settings, learning rate, epoch budget, optimizer (Adam), batch size and validation-based checkpoint selection (best validation macro F1). Cross entropy operates on logits. Accuracy is correct decisions / total, macro F1 averages per-class F1 with equal weight. Confusion matrices use actual row labels and predicted columns. Runtime includes validation checks, not loading/test evaluation. A noise-specific hyperparameter tuning study would require a separate validation corruption rather than tuning on this test.

## Recorded CPU result

Measured on the real AG News dataset using the command above: 2,400 training / 480 validation / 480 official held-out test examples; seed 42; 3 epochs; PyTorch 2.16.0+cpu. Each class has equal representation in the splits.

| Model | Clean accuracy | Clean macro F1 | Noisy accuracy | Noisy macro F1 | Parameters | Train + validation (s) |
|---|---:|---:|---:|---:|---:|---:|
| mean_pool | 65.83% | 0.6580 | 57.08% | 0.5630 | 576,292 | 1.53 |
| cnn | 64.17% | 0.6336 | 58.54% | 0.5740 | 599,620 | 7.50 |
| gated_cnn | 66.67% | 0.6601 | 62.29% | 0.6147 | 622,756 | 19.08 |
| noise_trained_cnn | 64.58% | 0.6408 | 63.33% | 0.6257 | 599,620 | 8.17 |

![Measured accuracy comparison](outputs/accuracy.png)

The simple mean-pooling model outperformed the plain CNN on clean test accuracy in this short run; gated CNN improved on the plain CNN by 2.50 percentage points on clean test and 3.75 on noisy test, but needed more parameters and time. Noise-trained CNN increased noisy-test accuracy by 4.79 points relative to the clean-trained CNN, while its clean-test accuracy was only 0.42 points higher. These are observations from one limited subset, not universal conclusions.

Check `outputs/run.txt` for measured training logs, `outputs/tests.txt` for smoke tests, and `python 06_text_cnn/test_models.py` to repeat tests.

## Student extension worksheet

Fill in after reviewing the reference and choosing/modifying your own design:

- Motivation and hypothesis:
- Precisely what changes relative to the plain CNN:
- Model/data configuration and why:
- What remains fixed for fair ablation:
- Your measured clean and corrupted accuracy / macro F1:
- Interpretation: did the extension improve performance, reduce it, or increase cost?
- Limitations and improvements:
