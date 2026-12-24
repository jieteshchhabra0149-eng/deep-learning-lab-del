# 08 · SimpleRNN, LSTM, GRU and masked sentiment classification

AI-assisted reference experiment for the DEL lab. Review and reproduce results before presenting or submitting your own work.

## Run

```bash
python -m pip install torch numpy matplotlib
python recurrent_comparison.py
```

The script runs on CPU, downloads the real sentiment data as needed, and writes plots under `outputs/`. Pass `--data your-sentiment-archive.zip` for an existing local data archive. No GPU is required.

## Experiments

1. Compare SimpleRNN, LSTM and GRU (hidden width 24) on a synthetic delayed-bit memory problem. The target is stored in timestep 1; the later timesteps are small independent noise. All three use the same training/test sequences, optimizer, learning rate, batch size, epoch count, clipping threshold, and random seed. Their different gating structures imply different numbers of parameters. Report held-out accuracy, trainable parameters and wall-clock training time.
2. For \(h_t=ah_{t-1}\), \(\partial h_T/\partial h_0=a^T\). Demonstrate the repeated-Jacobian effect for weights 0.5, 1.0 and 1.5 across lengths up to 40. Separately calculate a real PyTorch parameter gradient from the unrolled recurrence and use `clip_grad_norm_` with maximum norm 1.0. This scalar example isolates the mechanism; real nonlinear/gated RNNs have additional Jacobians.
3. Train a basic GRU sentiment classifier, a stacked two-layer GRU and a bidirectional GRU using a real sentiment dataset. Inputs of different lengths are padded, but packing masks all padding steps; an invariance assertion verifies adding extra padding does not affect outputs. Exact duplicate normalized sentences and conflicting duplicate labels are removed. A seeded class-stratified 70/15/15 train/validation/test split and training-only vocabulary are shared across models. Select checkpoints using validation accuracy, then evaluate accuracy and macro-F1 on the held-out test set. Training times depend on the host.

## Dataset

[Sentiment Labelled Sentences, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences), Kotzias et al. (2015), *From Group to Individual Labels using Deep Features* (KDD). 3,000 positive/negative sentence excerpts from Amazon, IMDb and Yelp. The original files are downloaded from UCI, not redistributed. The short runs are intended for controlled educational comparisons, not definitive rankings or a full sentiment benchmark.

## Viva prompts

Why can gates in LSTMs and GRUs preserve information? Why clip gradient norm rather than values individually? What changes in parameter count when adding layers or directions? Why is zero padding not simply a new vocabulary token that the RNN should process?

## Actual recorded CPU experiment

**Gradient example:** At length 40, gradient magnitude is about 9.09e-13 for recurrent weight 0.5, 1 for weight 1.0, and 1.11e7 for weight 1.5. Clipping the exploding parameter gradient reduced its norm from 3.84e6 to 1.

**Memory task (400 held-out examples):**

| Model | Accuracy | Parameters | Train time (s) |
|---|---:|---:|---:|
| SimpleRNN | 100% | 722 | 2.05 |
| LSTM | 100% | 2,738 | 2.73 |
| GRU | 100% | 2,066 | 4.41 |

All learned this particular relatively easy delayed-bit task; gating is not guaranteed to win on every problem.

**Sentiment task (448 held-out examples):**

| Model | Accuracy | Macro-F1 | Parameters | Train time (s) |
|---|---:|---:|---:|---:|
| Single GRU | 62.5% | 0.591 | 118,466 | 6.11 |
| Stacked GRU | 62.5% | 0.592 | 124,802 | 11.15 |
| Bidirectional GRU | 61.2% | 0.580 | 124,866 | 22.45 |

The initial source contained 3,000 rows; 2,979 remained after deduplication (2,084 training, 447 validation, 448 test). Padding invariance differences were exactly zero in this run. On this small dataset and short compute budget, deeper and bidirectional models do not improve accuracy. Larger data, embeddings and additional training could change the result.

See [raw execution log](outputs/run.txt), [gradient propagation](outputs/gradient_propagation.png), [memory learning curves](outputs/memory_curves.png), and [sentiment comparison](outputs/sentiment_results.png). Times include training and validation where used; actual wall-clock values vary by computer.
