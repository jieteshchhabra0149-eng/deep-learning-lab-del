"""Experiment 9: GRU classification with learned pooling over image patches.

The alternative patch order or gated pooling is an illustrative, AI-assisted
extension option for the student to review and adapt; not a claim of original
student design.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fashion_data import LABELS, load_fashion

PATCH = 7
GRID = 28 // PATCH
TOKENS = GRID * GRID


def make_patches(images, order="raster"):
    """(N,28,28) => (N,16,49), each row-major 7x7 patch a sequence item."""
    patches = images.unfold(1, PATCH, PATCH).unfold(2, PATCH, PATCH)
    patches = patches.contiguous().reshape(-1, TOKENS, PATCH * PATCH)
    if order == "serpentine":
        patches = patches[:, serpentine_order()]
    elif order != "raster":
        raise ValueError("Unknown patch order")
    return patches


def serpentine_order():
    return [r * GRID + c for r in range(GRID)
            for c in (range(GRID) if r % 2 == 0 else range(GRID - 1, -1, -1))]


class GRUClassifier(nn.Module):
    def __init__(self, hidden=48, pooling="last", order="raster"):
        super().__init__()
        self.pooling, self.order = pooling, order
        self.gru = nn.GRU(PATCH * PATCH, hidden, batch_first=True)
        if pooling == "attention":
            self.score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        elif pooling == "gated":
            self.score_tanh = nn.Linear(hidden, hidden)
            self.score_gate = nn.Linear(hidden, hidden)
            self.score_out = nn.Linear(hidden, 1)
        elif pooling != "last":
            raise ValueError("Unknown pooling type")
        self.head = nn.Linear(hidden, 10)

    def forward(self, images, return_attention=False):
        h, last = self.gru(make_patches(images, self.order))
        weights = None
        if self.pooling == "last":
            pooled = last[-1]
        else:
            if self.pooling == "gated":
                scores = self.score_out(torch.tanh(self.score_tanh(h)) *
                                        torch.sigmoid(self.score_gate(h))).squeeze(-1)
            else:
                scores = self.score(h).squeeze(-1)
            weights = torch.softmax(scores, dim=1)
            pooled = (h * weights.unsqueeze(-1)).sum(dim=1)
        logits = self.head(pooled)
        return (logits, weights) if return_attention else logits


def macro_f1(y, pred):
    values = []
    for c in range(10):
        tp = ((y == c) & (pred == c)).sum()
        fp = ((y != c) & (pred == c)).sum()
        fn = ((y == c) & (pred != c)).sum()
        denom = 2 * tp + fp + fn
        values.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(values))


def check_implementation():
    x = torch.arange(28 * 28).reshape(1, 28, 28).float()
    patch = make_patches(x)
    assert patch.shape == (1, 16, 49)
    assert torch.equal(patch[0, 0], x[0, :7, :7].reshape(-1))
    assert torch.equal(make_patches(x, "serpentine"), patch[:, serpentine_order()])
    model = GRUClassifier(pooling="attention")
    logits, alpha = model(x, return_attention=True)
    assert logits.shape == (1, 10)
    assert alpha.shape == (1, 16) and torch.allclose(alpha.sum(dim=-1), torch.ones(1))
    (logits.square().mean()).backward()
    assert model.score[0].weight.grad is not None
    print("PASS: patch extraction, serpentine mapping, attention normalization and gradients.")


def evaluate(model, loader, device):
    model.eval()
    ys, predictions = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            ys.append(y.numpy())
            predictions.append(pred.numpy())
    y, pred = np.concatenate(ys), np.concatenate(predictions)
    return float((y == pred).mean()), macro_f1(y, pred)


def train_and_evaluate(name, pooling, order, data_train, data_test, args, device):
    torch.manual_seed(args.seed)
    model = GRUClassifier(hidden=args.hidden, pooling=pooling, order=order).to(device)
    train_loader = DataLoader(data_train, batch_size=args.batch, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    test_loader = DataLoader(data_test, batch_size=args.batch)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    losses = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        losses.append(total / len(data_train))
        print(f"{name}: epoch {epoch + 1}/{args.epochs}, train loss {losses[-1]:.4f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    duration = time.perf_counter() - start
    accuracy, f1 = evaluate(model, test_loader, device)
    result = dict(name=name, pooling=pooling, patch_order=order,
                  accuracy=accuracy, macro_f1=f1,
                  parameters=sum(p.numel() for p in model.parameters()),
                  training_seconds=duration, train_loss=losses)
    print(f"RESULT {name}: accuracy={accuracy:.4f}, macro-F1={f1:.4f}, params={result['parameters']}, time={duration:.2f}s")
    return model, result


def plot_results(results, models, data_test, out, device):
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(10, 4))
    for r in results:
        ax.plot(range(1, len(r["train_loss"]) + 1), r["train_loss"], marker="o", label=r["name"])
    ax.set(xlabel="Epoch", ylabel="Training cross-entropy", title="Optimization")
    ax.legend(fontsize=8)
    bars.bar(range(len(results)), [r["accuracy"] for r in results], color=["#607d8b", "#1976d2", "#43a047"])
    bars.set_xticks(range(len(results)), [r["name"] for r in results], rotation=18, ha="right")
    bars.set(ylabel="Test accuracy", ylim=(0, 1), title="Held-out Fashion-MNIST")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=130)
    plt.close(fig)
    image, label = data_test[0]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(image.numpy(), cmap="gray")
    axes[0].set_title("True: " + LABELS[int(label)])
    for ax, model, r in zip(axes[1:], models[1:], results[1:]):
        model.eval()
        with torch.no_grad():
            logits, alpha = model(image[None].to(device), return_attention=True)
        weights = alpha[0].cpu().numpy()
        if r["patch_order"] == "serpentine":
            raster = np.zeros_like(weights)
            raster[serpentine_order()] = weights
            weights = raster
        ax.imshow(image.numpy(), cmap="gray")
        ax.imshow(weights.reshape(GRID, GRID), cmap="magma", alpha=.65,
                  interpolation="nearest", extent=(-.5, 27.5, 27.5, -.5))
        ax.set_title(f"{r['name']}\nPred: {LABELS[int(logits.argmax(1))]}", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Learned pooling weights (not causal explanations)")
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
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--extension", choices=["serpentine", "gated"], default="serpentine")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    check_implementation()
    train, test = load_fashion(args.cache, args.train, args.test, args.seed)
    datasets = (TensorDataset(torch.from_numpy(train[0]), torch.from_numpy(train[1])),
                TensorDataset(torch.from_numpy(test[0]), torch.from_numpy(test[1])))
    print(f"Dataset: Fashion-MNIST official train/test; balanced subsets {args.train}/{args.test}; seed={args.seed}; device={device}")
    configurations = [("GRU last state", "last", "raster"), ("Attention GRU", "attention", "raster")]
    configurations.append(("Serpentine attention", "attention", "serpentine") if args.extension == "serpentine"
                          else ("Gated attention", "gated", "raster"))
    models, results = [], []
    for name, pooling, order in configurations:
        model, result = train_and_evaluate(name, pooling, order, *datasets, args, device)
        models.append(model)
        results.append(result)
    plot_results(results, models, datasets[1], args.out, device)
    summary = {"dataset": "Fashion-MNIST", "train_size": args.train, "test_size": args.test,
               "seed": args.seed, "epochs": args.epochs, "device": str(device),
               "extension": args.extension, "results": results}
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Outputs saved:", args.out)


if __name__ == "__main__":
    main()
