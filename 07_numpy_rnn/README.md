# 07 · NumPy RNN, BPTT, and spoken digits

AI-assisted reference implementation for the DEL lab. Review the derivations, reproduce the experiment and explain the results independently before any evaluation.

## Run

From this directory:

```bash
python -m pip install numpy scipy matplotlib
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python rnn_mfcc.py
```

The script obtains the **Free Spoken Digit Dataset (FSDD)**, computes MFCC sequences locally, trains an RNN entirely in NumPy, and generates learning curves, hidden-state heatmap and a held-out-speaker confusion matrix under `outputs/`. The course did not provide prepared MFCC data, so the script derives the sequences directly from authentic WAV clips. If already downloaded, specify `--data path/to/fsdd.zip`.

## Method

- Artificial recurrent unit: \(h_t=\tanh(x_tW_x+h_{t-1}W_h+b_h)\).
- Mean-pooled hidden states feed a linear 10-class softmax, optimized with cross-entropy and Adam. The direct gradient from mean pooling is injected at every timestep as the recurrence is traversed backward.
- Central finite differences verify **every** parameter of a tiny network using \(\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}\).
- The MFCC pipeline performs pre-emphasis, overlapping Hann windows, FFT power spectra, 26 triangular mel filters, log energies and orthonormal DCT (13 coefficients). Each utterance's coefficient trajectory is interpolated onto 24 timesteps.
- Split by **speaker**, not clips: train, validation and test speaker identities are disjoint. Standardization statistics come only from training utterances; validation accuracy selects the checkpoint and test is used once. This is deliberately different from FSDD's standard split by recording index, to test speaker generalization.
- Fixed random seeds; short CPU experiment, not a state-of-the-art benchmark.

## Source

[FSDD official repository](https://github.com/Jakobovski/free-spoken-digit-dataset), pinned commit [26eb9aa](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1). Dataset is CC BY-SA 4.0; recordings are downloaded on demand and not redistributed here. Installed packages retain their own licences.

## Viva prompts

Why is BPTT a chain rule across time? Why does numerical gradient checking use central differences? Why use a held-out speaker rather than splitting recordings randomly? Why does mean pooling allow each timestep to contribute to the classifier output?

## Recorded result

The included actual CPU run used 2,000 train clips (four speakers), 500 validation clips (the fifth speaker), and 500 held-out test clips (the sixth speaker). Maximum absolute gradient discrepancy was less than 1e-11. Best validation accuracy was **83.8%**, and independent held-out-speaker accuracy was **84.4%** (422/500). The confusion matrix highlights some persistent cross-speaker confusions, notably digit 6 predicted as 3.

See [raw output](outputs/run.txt), [training curves](outputs/learning_curves.png), [hidden-state evolution](outputs/hidden_state.png), and [confusion matrix](outputs/confusion_matrix.png).
