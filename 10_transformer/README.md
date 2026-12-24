# 10 · Compact Transformer encoder for image-patch classification

**AI-assisted reference implementation.** Learned positional embeddings
are an illustrative extension option. The student should select, adapt and
explain their own extension; this repository does not claim independent
student authorship of the example.

## Objective and architecture

Build explicit scaled dot-product attention, multi-head attention,
sinusoidal positional encoding, and an encoder block with padding masks.
Train a compact Transformer on Fashion-MNIST and compare against a
convolutional classifier and a learned-positional-encoding variant.

- 28×28 image → sixteen 7×7 patches → 49-dimensional patch vectors.
- Four dummy zero padding patches make a 20-token sequence. The valid
  mask prevents attending to padded keys and zeros padded query states.
- Map patches to 48 dimensions and add positional information.
- Use 4 heads (12 dimensions/head) in each of two encoder blocks.
- Compute scores QKᵀ / √d, mask invalid keys before softmax, multiply by V,
  concatenate heads, project, and apply residual connections, LayerNorm,
  and a feed-forward network with GELU.
- Mean-pool valid outputs only, then classify into ten classes.

A separate CNN baseline uses two convolution, ReLU and max-pooling stages,
then a small dense classifier. The common dataset subset, seed and
training steps provide a controlled comparison; parameter counts vary.

The implementation check verifies dot-product attention against a
hand-calculated example, sinusoidal encoding, attention normalization,
multi-head shapes, padded key/query weights, output invariance when padded
inputs are changed, and backpropagation to attention weights.

## Run

From the repository root (Python with NumPy, Matplotlib and PyTorch):

```bash
python 10_transformer/transformer.py --cache .data/fashion --train 2000 --test 600 --epochs 4 --seed 42
```

The loader checks original dataset hashes. It samples equal numbers from
the ten classes using the official train/test splits. The same train/test
samples, number of epochs, optimizer and seed are used for each model.
No tuning to test labels is performed. To run only the CNN and original
Transformer, use `--no-extension`.

Outputs: `metrics.json` (accuracy, macro-F1 averaged over all ten classes,
parameter count, measured training time, peak allocated GPU memory and
per-epoch loss), `comparison.png`, `attention.png`. GPU memory is recorded
as N/A on CPU (JSON null), not fabricated; with CUDA use `--device cuda`
and memory is measured using `torch.cuda.max_memory_allocated` during
training (not total process memory). The attention image shows the final
layer's mean over heads and mean received attention by image patch; this
is a descriptive visualization, not a causal explanation.

This CPU-friendly small-data demonstration is educational; it is neither
a full-data benchmark nor a state-of-the-art accuracy claim.

Data source: [Zalando Research Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
(MIT license in upstream repository); the original gzip files may be
retrieved from the official repository, S3 host, or TensorFlow mirror.

## Recorded CPU run

| Model | Test accuracy | Macro-F1 | Parameters | Training seconds | GPU peak |
|---|---:|---:|---:|---:|---:|
| CNN baseline | 73.50% | 0.7373 | 55,338 | 10.79 | N/A (CPU) |
| Transformer sinusoidal | 66.00% | 0.6541 | 40,810 | 6.82 | N/A (CPU) |
| Transformer learned PE | 68.50% | 0.6787 | 41,770 | 6.92 | N/A (CPU) |

The CNN gave the strongest measured accuracy and macro-F1 in this small run.
Learned positional embeddings improved over the sinusoidal Transformer, but
also increased the parameter count. Do not infer robust superiority from a
single seed, short training, or small subset.

![Comparison](outputs/comparison.png)

![Attention visualization](outputs/attention.png)
