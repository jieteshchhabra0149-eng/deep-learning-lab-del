"""Experiment 10: implement a compact Transformer and compare with a CNN.

An optional learned positional embedding is an illustrative AI-assisted
extension. Student should select/modify and explain own design for evaluation.
"""
import argparse
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from fashion_data import LABELS, load_fashion

PATCH = 7
GRID = 28 // PATCH
TOKENS = GRID * GRID
MAX_LEN = 20


def scaled_dot_product_attention(q, k, v, key_mask=None, query_mask=None):
    """Q[K,V] shape (B,H,L,D); mask True denotes a valid sequence position."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if key_mask is not None:
        if not key_mask.any(dim=-1).all():
            raise ValueError("Every sample needs at least one valid key")
        scores = scores.masked_fill(~key_mask[:, None, None, :], float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    if query_mask is not None:
        weights = weights * query_mask[:, None, :, None]
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Separate Q/K/V projections, split heads, attend, concatenate + project."""
    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("Model dimension must be divisible by heads")
        self.heads, self.depth = heads, dim // heads
        self.q, self.k, self.v, self.out = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x, valid):
        b, l, _ = x.shape
        def split(project):
            return project(x).reshape(b, l, self.heads, self.depth).transpose(1, 2)
        y, weights = scaled_dot_product_attention(split(self.q), split(self.k),
                                                  split(self.v), valid, valid)
        y = y.transpose(1, 2).contiguous().reshape(b, l, -1)
        return self.out(y) * valid.unsqueeze(-1), weights


def sinusoidal_position_encoding(max_len, dim):
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    scale = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(max_len, dim)
    pe[:, 0::2] = torch.sin(pos * scale)
    pe[:, 1::2] = torch.cos(pos * scale[:pe[:, 1::2].shape[1]])
    return pe


class EncoderBlock(nn.Module):
    def __init__(self, dim, heads, ff_dim):
        super().__init__()
        self.attn = MultiHeadAttention(dim, heads)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, dim))

    def forward(self, x, valid):
        a, weights = self.attn(x, valid)
        x = self.norm1(x + a)
        x = self.norm2(x + self.ff(x))
        return x * valid.unsqueeze(-1), weights


def patch_tokens(images, padding=MAX_LEN - TOKENS):
    tokens = images.unfold(1, PATCH, PATCH).unfold(2, PATCH, PATCH)
    tokens = tokens.contiguous().reshape(-1, TOKENS, PATCH * PATCH)
    padded = F.pad(tokens, (0, 0, 0, padding))
    valid = torch.ones(len(images), TOKENS, dtype=torch.bool, device=images.device)
    valid = F.pad(valid, (0, padding), value=False)
    return padded, valid


class TransformerClassifier(nn.Module):
    def __init__(self, dim=48, heads=4, layers=2, positional="sinusoidal"):
        super().__init__()
        self.patch_embed = nn.Linear(PATCH * PATCH, dim)
        self.positional = positional
        if positional == "learned":
            self.position = nn.Parameter(torch.empty(MAX_LEN, dim))
            nn.init.normal_(self.position, std=.02)
        elif positional == "sinusoidal":
            self.register_buffer("position", sinusoidal_position_encoding(MAX_LEN, dim))
        else:
            raise ValueError("Unknown positional encoding")
        self.blocks = nn.ModuleList(EncoderBlock(dim, heads, dim * 2) for _ in range(layers))
        self.head = nn.Linear(dim, 10)

    def forward_tokens(self, tokens, valid, return_attention=False):
        x = self.patch_embed(tokens) + self.position[:tokens.shape[1]]
        x = x * valid.unsqueeze(-1)
        weights = None
        for block in self.blocks:
            x, weights = block(x, valid)
        pooled = (x * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        logits = self.head(pooled)
        return (logits, weights) if return_attention else logits

    def forward(self, images, return_attention=False):
        return self.forward_tokens(*patch_tokens(images), return_attention=return_attention)


class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 32), nn.ReLU(), nn.Linear(32, 10))
    def forward(self, x):
        return self.net(x[:, None])


def check_implementation():
    # Hand-computed, one query with two keys: QK/sqrt(2) = [1/sqrt(2),0].
    q = torch.tensor([[[[1., 0.]]]])
    k = torch.tensor([[[[1., 0.], [0., 1.]]]])
    v = torch.tensor([[[[2., 0.], [0., 4.]]]])
    output, weights = scaled_dot_product_attention(q, k, v)
    w = math.exp(1 / math.sqrt(2)) / (math.exp(1 / math.sqrt(2)) + 1)
    assert torch.allclose(weights[0, 0, 0], torch.tensor([w, 1 - w]), atol=1e-6)
    assert torch.allclose(output[0, 0, 0], torch.tensor([2 * w, 4 * (1 - w)]), atol=1e-6)
    pe = sinusoidal_position_encoding(20, 48)
    assert torch.allclose(pe[0, 0::2], torch.zeros(24))
    assert torch.allclose(pe[0, 1::2], torch.ones(24))
    model = TransformerClassifier().eval()
    images = torch.rand(2, 28, 28)
    tokens, valid = patch_tokens(images)
    logits, alpha = model.forward_tokens(tokens, valid, return_attention=True)
    assert alpha.shape == (2, 4, 20, 20)
    assert torch.all(alpha[:, :, :, TOKENS:] == 0)  # no pad-key attention
    assert torch.all(alpha[:, :, TOKENS:, :] == 0)  # pad-query rows are zero
    assert torch.allclose(alpha[:, :, :TOKENS, :].sum(-1),
                          torch.ones(2, 4, TOKENS), atol=1e-6)
    changed = tokens.clone()
    changed[:, TOKENS:] = 1000 * torch.rand_like(changed[:, TOKENS:])
    assert torch.allclose(model.forward_tokens(changed, valid), logits, atol=1e-6)
    logits.square().mean().backward()
    assert model.blocks[0].attn.q.weight.grad is not None
    print("PASS: analytic attention, positional encoding, multi-head shapes, masks, padding invariance, backprop.")


def macro_f1(y, pred):
    f1 = []
    for c in range(10):
        tp = ((y == c) & (pred == c)).sum()
        fp = ((y != c) & (pred == c)).sum()
        fn = ((y == c) & (pred != c)).sum()
        denom = 2 * tp + fp + fn
        f1.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1))


def evaluate(model, loader, device):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            ys.append(y.numpy())
            preds.append(model(x.to(device)).argmax(1).cpu().numpy())
    y, pred = np.concatenate(ys), np.concatenate(preds)
    return float((y == pred).mean()), macro_f1(y, pred)


def train(name, model_factory, train_data, test_data, args, device):
    torch.manual_seed(args.seed)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = model_factory().to(device)
    loader = DataLoader(train_data, batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses = []
    if gpu:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        losses.append(total / len(train_data))
        print(f"{name}: epoch {epoch + 1}/{args.epochs}, train loss={losses[-1]:.4f}", flush=True)
    if gpu:
        torch.cuda.synchronize(device)
    duration = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 1024**2 if gpu else None
    acc, f1 = evaluate(model, DataLoader(test_data, batch_size=args.batch), device)
    result = {"name": name, "accuracy": acc, "macro_f1": f1,
              "parameters": sum(p.numel() for p in model.parameters()),
              "training_seconds": duration, "peak_allocated_gpu_MiB": peak, "train_loss": losses}
    print(f"RESULT {name}: accuracy={acc:.4f}, macro-F1={f1:.4f}, params={result['parameters']}, time={duration:.2f}s, GPU peak alloc={peak if peak is not None else 'N/A (CPU)'}")
    # Keeping model on CPU lets GPU measurements exclude previous models.
    return model.to("cpu"), result


def save_plots(results, models, test_data, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for r in results:
        axes[0].plot(np.arange(1, len(r["train_loss"]) + 1), r["train_loss"],
                     marker="o", label=r["name"])
    axes[0].set(xlabel="Epoch", ylabel="Training cross-entropy", title="Optimization")
    axes[0].legend(fontsize=8)
    index = np.arange(len(results))
    axes[1].bar(index - .17, [r["accuracy"] for r in results], .34, label="Accuracy")
    axes[1].bar(index + .17, [r["macro_f1"] for r in results], .34, label="Macro F1")
    axes[1].set_xticks(index, [r["name"] for r in results], rotation=20, ha="right")
    axes[1].set(ylim=(0, 1), title="Held-out Fashion-MNIST")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=130)
    plt.close(fig)
    image, label = test_data[0]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    axs[0].imshow(image.numpy(), cmap="gray")
    axs[0].set_title("True: " + LABELS[int(label)])
    axs[0].axis("off")
    model = models[1].eval()
    with torch.no_grad():
        logits, attn = model(image.unsqueeze(0), return_attention=True)
    matrix = attn[0, :, :TOKENS, :TOKENS].mean(dim=0).numpy()
    im = axs[1].imshow(matrix, cmap="viridis", aspect="auto")
    axs[1].set(xlabel="Key patch", ylabel="Query patch", title="Mean over final-layer heads")
    fig.colorbar(im, ax=axs[1], fraction=.046)
    axs[2].imshow(image.numpy(), cmap="gray")
    axs[2].imshow(matrix.mean(axis=0).reshape(GRID, GRID), cmap="magma", alpha=.65,
                  interpolation="nearest", extent=(-.5, 27.5, 27.5, -.5))
    axs[2].set_title("Mean received attention\nPred: " + LABELS[int(logits.argmax(1))], fontsize=9)
    axs[2].axis("off")
    fig.suptitle("Attention visualization (not proof of causal importance)")
    fig.tight_layout()
    fig.savefig(out / "attention.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".data/fashion"))
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--test", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--no-extension", action="store_true", help="Compare baseline CNN and sinusoidal Transformer only")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    check_implementation()
    train_split, test_split = load_fashion(args.cache, args.train, args.test, args.seed)
    train_data = TensorDataset(torch.from_numpy(train_split[0]), torch.from_numpy(train_split[1]))
    test_data = TensorDataset(torch.from_numpy(test_split[0]), torch.from_numpy(test_split[1]))
    print(f"Dataset: Fashion-MNIST official train/test; balanced subsets {args.train}/{args.test}; seed={args.seed}; device={device}")
    runs = [("CNN baseline", CNNClassifier),
            ("Transformer sinusoidal", TransformerClassifier)]
    if not args.no_extension:
        runs.append(("Transformer learned PE", lambda: TransformerClassifier(positional="learned")))
    models, results = [], []
    for name, factory in runs:
        model, result = train(name, factory, train_data, test_data, args, device)
        models.append(model)
        results.append(result)
    save_plots(results, models, test_data, args.out)
    summary = {"dataset": "Fashion-MNIST", "train_size": args.train, "test_size": args.test,
               "epochs": args.epochs, "seed": args.seed, "learning_rate": args.lr,
               "device": str(device), "gpu_memory_definition": "peak PyTorch allocated GPU memory during training; null on CPU",
               "results": results}
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Outputs saved:", args.out)


if __name__ == "__main__":
    main()
