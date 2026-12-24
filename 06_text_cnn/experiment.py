"""DEL Program 6: AG News text classification; AI-assisted reference exercise.

Run: python experiment.py --cache /path/to/data
The extension options are illustrative designs for discussion/modification, not
evidence of an independently student-designed extension.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import islice
import random
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
CLASSES = ("World", "Sports", "Business", "Sci/Tech")
PAD, UNK = 0, 1
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

def download_csv(cache, name):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if not path.is_file():
        tmp = path.with_suffix(".part")
        print(f"Downloading: {URL + name}", flush=True)
        urllib.request.urlretrieve(URL + name, tmp)
        tmp.replace(path)
    return path

def read_data(path, prefix=0):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = [(int(r[0]) - 1, " ".join(r[1:])) for r in (islice(reader, prefix) if prefix else reader) if len(r) >= 3]
    if not rows or {label for label, _ in rows} != set(range(4)):
        raise ValueError(f"Unexpected AG News format: {path}")
    return rows

def stratified(rows, n, seed):
    groups = defaultdict(list)
    for r in rows:
        groups[r[0]].append(r)
    rng = random.Random(seed)
    for items in groups.values():
        rng.shuffle(items)
    out = []
    for label in sorted(groups):
        quota = n // 4 + (label < n % 4)
        if len(groups[label]) < quota:
            raise ValueError("Requested subset too large")
        out.extend(groups[label][:quota])
    rng.shuffle(out)
    return out

def tokenize(text):
    return TOKEN.findall(text.lower())

def make_vocab(train, limit):
    counts = Counter(w for _, text in train for w in tokenize(text))
    # Deterministic frequency and alphabetical tie-break; only training text.
    tokens = sorted(counts, key=lambda w: (-counts[w], w))[:limit]
    return {w: i + 2 for i, w in enumerate(tokens)}

def noisy_text(text, rng, amount):
    """Swap adjacent interior characters in selected words (first/last stay)."""
    def swap(match):
        word = match.group(0)
        if len(word) < 5 or not word.isalpha() or rng.random() >= amount:
            return word
        j = rng.randint(1, len(word)-3)
        return word[:j] + word[j+1] + word[j] + word[j+2:]
    return TOKEN.sub(swap, text.lower())

def tensorize(rows, vocab, length, noise=0.0, seed=0):
    xs, ys = [], []
    rng = random.Random(seed)
    for label, text in rows:
        if noise:
            text = noisy_text(text, rng, noise)
        ids = [vocab.get(t, UNK) for t in tokenize(text)[:length]]
        if not ids:
            ids = [UNK]
        xs.append(ids + [PAD] * (length - len(ids)))
        ys.append(label)
    return TensorDataset(torch.tensor(xs), torch.tensor(ys))

class MeanPool(nn.Module):
    def __init__(self, vocab, width, classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width, padding_idx=PAD)
        self.classifier = nn.Linear(width, classes)

    def forward(self, x):
        mask = x.ne(PAD).unsqueeze(-1)
        emb = self.embedding(x)
        return self.classifier((emb * mask).sum(1) / mask.sum(1).clamp(min=1))

class MultiKernelCNN(nn.Module):
    """Conv1d with three kernel widths, masked global max pooling."""
    def __init__(self, vocab, width, classes, channels=32, gated=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(width, channels, k, padding=k//2) for k in (3, 5, 7))
        self.gates = nn.ModuleList(nn.Conv1d(width, channels, k, padding=k//2)
                                   for k in (3, 5, 7)) if gated else None
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(channels * 3, classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        mask = x.ne(PAD).unsqueeze(1)
        pooled = []
        for i, conv in enumerate(self.convs):
            feature = torch.relu(conv(emb))
            if self.gates is not None:
                feature = feature * torch.sigmoid(self.gates[i](emb))
            # Do not pool output positions centered on padding.
            feature = feature.masked_fill(~mask, -torch.inf)
            pooled.append(feature.amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))

def scores(model, data, batch):
    model.eval()
    confusion = torch.zeros((4, 4), dtype=torch.int64)
    with torch.no_grad():
        for x, y in DataLoader(data, batch_size=batch):
            p = model(x).argmax(1)
            confusion += torch.bincount(y*4+p, minlength=16).reshape(4, 4)
    cm = confusion.to(torch.float64)
    f1 = (2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp(min=1)).mean()
    acc = cm.diag().sum() / cm.sum()
    return float(acc), float(f1), confusion.tolist()

def fit(model, data, val, args, name):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(data, batch_size=args.batch, shuffle=True, generator=gen)
    history, best, best_state = [], -1.0, None
    start = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(y)
        val_acc, val_f1, _ = scores(model, val, args.batch)
        row = dict(epoch=epoch, train_loss=total/len(data), validation_accuracy=val_acc,
                   validation_macro_f1=val_f1)
        history.append(row)
        if val_f1 > best:
            best = val_f1
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        print(f"{name:17s} epoch {epoch}: loss={row['train_loss']:.4f}, val acc={val_acc:.4f}, val F1={val_f1:.4f}", flush=True)
    model.load_state_dict(best_state)
    return history, time.perf_counter() - start

def plot_results(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not available; skipped plot")
        return
    names = [r["model"] for r in results]
    x = list(range(len(names)))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([i-.19 for i in x], [r["test_accuracy"] for r in results], .38, label="Clean test")
    ax.bar([i+.19 for i in x], [r["noisy_test_accuracy"] for r in results], .38, label="Spelling-noise test")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(axis="y", alpha=.22)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=HERE/".data")
    p.add_argument("--output", type=Path, default=HERE/"outputs")
    p.add_argument("--train", type=int, default=4000)
    p.add_argument("--train-prefix", type=int, default=0, help="Take this many rows from the official training CSV before stratification (0 = all).")
    p.add_argument("--val", type=int, default=800)
    p.add_argument("--test", type=int, default=800)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--vocab", type=int, default=12000)
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--extension", choices=["gated", "spelling", "both", "none"], default="both")
    p.add_argument("--noise", type=float, default=.12)
    args = p.parse_args()
    assert min(args.train, args.val, args.test, args.epochs, args.batch, args.length, args.vocab) > 0
    assert 0 <= args.noise <= 1
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    raw = read_data(download_csv(args.cache, "train.csv"), args.train_prefix)
    if len(raw) != (args.train_prefix or 120000):
        raise ValueError("Training CSV has fewer than the requested prefix rows")
    official_test = read_data(download_csv(args.cache, "test.csv"))
    if len(official_test) != 7600:
        raise ValueError("Expected 7600 rows in the complete official AG News test CSV")
    # Stratified selection once, then independent stratified train/val partitions.
    selected = stratified(raw, args.train+args.val, args.seed)
    train = stratified(selected, args.train, args.seed+1)
    remaining = Counter(train)
    val = []
    for row in selected:
        if remaining[row]:
            remaining[row] -= 1
        else:
            val.append(row)
    test = stratified(official_test, args.test, args.seed+2)
    assert len(val) == args.val
    vocab = make_vocab(train, args.vocab)
    clean_train = tensorize(train, vocab, args.length)
    val_data = tensorize(val, vocab, args.length)
    test_data = tensorize(test, vocab, args.length)
    noisy_test = tensorize(test, vocab, args.length, noise=args.noise, seed=args.seed+3)
    # Fixed training corruption (does not see validation or test).
    noisy_train = tensorize(train, vocab, args.length, noise=args.noise, seed=args.seed+4)
    cases = [("mean_pool", MeanPool, clean_train), ("cnn", MultiKernelCNN, clean_train)]
    if args.extension in ("gated", "both"):
        cases.append(("gated_cnn", lambda v,w,c:MultiKernelCNN(v,w,c,gated=True), clean_train))
    if args.extension in ("spelling", "both"):
        cases.append(("noise_trained_cnn", MultiKernelCNN, noisy_train))
    print(f"AG News real rows: candidate train pool={len(raw)}, test pool={len(official_test)}; selected {len(train)} train/{len(val)} val/{len(test)} official test; vocab={len(vocab)+2}, seed={args.seed}, torch={torch.__version__}", flush=True)
    results = []
    for name, constructor, data in cases:
        torch.manual_seed(args.seed)
        model = constructor(len(vocab)+2, 48, 4)
        history, elapsed = fit(model, data, val_data, args, name)
        acc, f1, confusion = scores(model, test_data, args.batch)
        nacc, nf1, nconf = scores(model, noisy_test, args.batch)
        r = dict(model=name, test_accuracy=acc, test_macro_f1=f1,
                 noisy_test_accuracy=nacc, noisy_test_macro_f1=nf1,
                 parameters=sum(p.numel() for p in model.parameters()), train_seconds=elapsed,
                 test_confusion_matrix=confusion, noisy_test_confusion_matrix=nconf,
                 history=history)
        results.append(r)
        print(f"{name:17s} test accuracy={acc:.4f}, macro-F1={f1:.4f}; noisy acc={nacc:.4f}, noisy F1={nf1:.4f}; parameters={r['parameters']:,}; {elapsed:.2f}s", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: v for k,v in vars(args).items() if k not in {"cache","output"}}
    with (args.output/"metrics.json").open("w", encoding="utf-8") as f:
        json.dump(dict(dataset="AG News (official train/test CSV)", class_names=CLASSES,
                       train_rows=len(raw), test_rows=len(official_test),
                       config=config, torch=str(torch.__version__), device="CPU",
                       results=results), f, indent=2)
    plot_results(results, args.output/"accuracy.png")
    print("Saved measured results (metrics.json and accuracy.png)")
if __name__ == "__main__":
    main()
