"""DEL experiment 3: gradient descent, optimizers and regularization.

AI-assisted learning/reference implementation. Reproduce with python training.py.
All models in this file are NumPy implementations, rather than library estimators.
"""
from __future__ import annotations
import os
# Limit BLAS threads so that small matrix operations do not oversubscribe a CPU.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/del03-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/del03-cache")

import argparse
import csv
import gzip
import hashlib
import json
import struct
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 42
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
FILENAMES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)
# Canonical checksums from the original Fashion-MNIST repository.
MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_fashion(data_dir: Path) -> tuple[np.ndarray, ...]:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILENAMES:
        p = data_dir / name
        if not p.exists() or md5sum(p) != MD5[name]:
            tmp = p.with_suffix(".tmp")
            print(f"Downloading {name} ...", flush=True)
            req = urllib.request.Request(f"{SOURCE}/{name}", headers={"User-Agent": "DEL03 educational example"})
            with urllib.request.urlopen(req, timeout=90) as r, tmp.open("wb") as f:
                while block := r.read(2**20):
                    f.write(block)
            if md5sum(tmp) != MD5[name]:
                tmp.unlink()
                raise ValueError(f"Checksum mismatch: {name}")
            tmp.replace(p)

    def images(name: str) -> np.ndarray:
        with gzip.open(data_dir / name, "rb") as f:
            magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
            assert magic == 2051 and rows == cols == 28
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(count, rows * cols)

    def labels(name: str) -> np.ndarray:
        with gzip.open(data_dir / name, "rb") as f:
            magic, count = struct.unpack(">II", f.read(8))
            assert magic == 2049
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(count).astype(np.int64)

    return images(FILENAMES[0]), labels(FILENAMES[1]), images(FILENAMES[2]), labels(FILENAMES[3])


def balanced_indices(y: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:per_class] for c in range(10)])
    return rng.permutation(idx)


def fashion_splits(data_dir: Path):
    x, y, xt, yt = fetch_fashion(data_dir)
    # Draw one stratified pool from original training data and partition each class.
    rng = np.random.default_rng(SEED)
    train_idx, val_idx = [], []
    for k in range(10):
        indices = rng.permutation(np.flatnonzero(y == k))
        train_idx.extend(indices[:150])
        val_idx.extend(indices[150:200])
    it = balanced_indices(yt, 100, SEED + 1)
    tr, va = rng.permutation(train_idx), rng.permutation(val_idx)
    assert not np.intersect1d(tr, va).size
    return (x[tr].astype(np.float32)/255, y[tr], x[va].astype(np.float32)/255, y[va],
            xt[it].astype(np.float32)/255, yt[it])


def toy_gd(out: Path):
    rng = np.random.default_rng(11)
    x = np.linspace(-1, 1, 60)
    X = np.column_stack((x, np.ones_like(x)))
    y = 2.7*x - 0.6 + rng.normal(0, 0.12, len(x))
    losses = {}
    rows = []
    for label, bs in (("Batch", 60), ("Stochastic", 1), ("Mini-batch", 10)):
        w = np.zeros(2)
        rg = np.random.default_rng(SEED)
        curve = []
        for _ in range(70):
            idx = rg.permutation(len(y))
            for start in range(0, len(y), bs):
                i = idx[start:start + bs]
                grad = 2 * X[i].T @ (X[i] @ w-y[i]) / len(i)
                w -= 0.025 * grad
            curve.append(float(np.mean((X @ w-y)**2)))
        losses[label]=curve
        rows.append({"method": label, "batch_size": bs, "epochs": 70,
                     "updates": 70*(len(y)//bs), "slope": round(float(w[0]), 5),
                     "intercept": round(float(w[1]), 5), "mse": round(curve[-1], 6)})
        print(f"{label:12s}: updates={rows[-1]['updates']:4d}, MSE={curve[-1]:.6f}, w={w}")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, curve in losses.items():
        ax.plot(np.arange(1, len(curve)+1), curve, label=label)
    ax.set(title="Gradient descent on a noisy linear regression task", xlabel="Epoch (one full pass)",
           ylabel="MSE", yscale="log")
    ax.legend(); fig.tight_layout(); fig.savefig(out/"01_gradient_descent.png", dpi=125); plt.close(fig)
    return rows


@dataclass(frozen=True)
class Config:
    optimizer: str = "adam"
    lr: float = 0.002
    schedule: bool = False
    hidden: int = 64
    batch: int = 64
    epochs: int = 12
    dropout: float = 0.
    l2: float = 0.
    augmentation: bool = False
    early_stop: bool = False
    residual: bool = False
    patience: int = 4


def scalar_metrics(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    # Stable logsumexp/cross-entropy using logit shift.
    shifted = logits - logits.max(axis=1, keepdims=True)
    logden = np.log(np.exp(shifted).sum(axis=1))
    loss = np.mean(logden - shifted[np.arange(len(y)), y])
    return float(loss), float(np.mean(np.argmax(logits, axis=1) == y))


class MLP:
    def __init__(self, width: int, residual: bool, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.residual = residual
        self.p = {
            "W1": (rng.standard_normal((784, width)) * np.sqrt(2 / 784)).astype(np.float32),
            "b1": np.zeros(width, np.float32),
            "W2": (rng.standard_normal((width, width)) * np.sqrt(2 / width)).astype(np.float32),
            "b2": np.zeros(width, np.float32),
            "W3": (rng.standard_normal((width, 10)) * np.sqrt(2 / width)).astype(np.float32),
            "b3": np.zeros(10, np.float32),
        }

    def forward(self, x: np.ndarray, train=False, dropout=0., rng=None):
        p = self.p
        z1 = x @ p["W1"] + p["b1"]
        a = np.maximum(z1,0)
        z2 = a @ p["W2"] + p["b2"]
        if self.residual: z2 = z2 + a
        h = np.maximum(z2,0)
        mask = (rng.random(h.shape) >= dropout).astype(np.float32)/(1-dropout) if train and dropout else 1.
        hd = h * mask
        logits = hd @ p["W3"] + p["b3"]
        return logits, (x, z1, a, z2, hd, mask)

    def backward(self, logits, cache, y, l2=0.):
        x, z1, a, z2, hd, mask = cache
        p = self.p
        e = np.exp(logits-logits.max(axis=1, keepdims=True))
        d = e/e.sum(axis=1, keepdims=True)
        d[np.arange(len(y)),y] -= 1.
        d /= len(y)
        dz2 = ((d @ p["W3"].T) * mask) * (z2 > 0)
        da = dz2 @ p["W2"].T
        if self.residual: da = da + dz2
        dz1 = da * (z1 > 0)
        return {"W3": hd.T @ d + l2*p["W3"], "b3": d.sum(axis=0),
                "W2": a.T @ dz2 + l2*p["W2"], "b2": dz2.sum(axis=0),
                "W1": x.T @ dz1 + l2*p["W1"], "b1": dz1.sum(axis=0)}

    def count(self):
        return sum(p.size for p in self.p.values())

    def evaluate(self, x, y):
        return scalar_metrics(self.forward(x)[0], y)


class Optimizer:
    def __init__(self, name, params):
        self.name = name
        self.v = {k: np.zeros_like(x) for k,x in params.items()}
        self.s = {k: np.zeros_like(x) for k,x in params.items()}
        self.t = 0

    def gradients(self, model, x, y, cfg, rng):
        # Nesterov computes the gradient after moving to a look-ahead point.
        if self.name == "nesterov":
            saved = model.p
            model.p = {k: p + 0.9*self.v[k] for k,p in saved.items()}
        try:
            logits, cache = model.forward(x, True, cfg.dropout, rng)
            return model.backward(logits, cache, y, cfg.l2)
        finally:
            if self.name == "nesterov": model.p = saved

    def step(self, params, grads, lr):
        self.t += 1
        for k,p in params.items():
            g = grads[k]
            if self.name in ("momentum", "nesterov"):
                self.v[k] = 0.9*self.v[k] - lr*g
                p += self.v[k]
            elif self.name == "rmsprop":
                self.s[k] = .9*self.s[k]+.1*g*g
                p -= lr*g/(np.sqrt(self.s[k])+1e-8)
            elif self.name == "adam":
                self.v[k] = 0.9*self.v[k]+0.1*g
                self.s[k] = 0.999*self.s[k]+0.001*g*g
                m = self.v[k]/(1-0.9**self.t)
                v = self.s[k]/(1-0.999**self.t)
                p -= lr*m/(np.sqrt(v)+1e-8)
            else:
                raise ValueError(self.name)


def shifted_images(x, rng):
    """Translate each image by at most two pixels; use zero-fill, not wrap-around."""
    x = x.reshape(-1,28,28)
    padded = np.pad(x,((0,0),(2,2),(2,2)))
    shifts = rng.integers(0,5,size=(len(x),2))
    result = np.stack([padded[i,a:a+28,b:b+28] for i,(a,b) in enumerate(shifts)])
    return result.reshape(len(x),784)


def finite_difference_check():
    rng=np.random.default_rng(79)
    x=rng.uniform(0,1,size=(3,784)).astype(np.float32)
    y=np.array([0,1,2])
    for residual in (False, True):
        m=MLP(4,residual,79)
        # Use float64 for numerical accuracy.
        m.p={k:p.astype(np.float64) for k,p in m.p.items()}
        x64=x.astype(np.float64)
        z,c=m.forward(x64)
        g=m.backward(z,c,y)
        maxerr=0.
        for k,p in m.p.items():
            for flat in (0, p.size-1):
                idx=np.unravel_index(flat,p.shape)
                old=p[idx]; eps=1e-5
                p[idx]=old+eps; plus=m.evaluate(x64,y)[0]
                p[idx]=old-eps; minus=m.evaluate(x64,y)[0]
                p[idx]=old
                maxerr=max(maxerr, abs(float((plus-minus)/(2*eps)-g[k][idx])))
        assert maxerr<1e-5, (residual,maxerr)
        print(f"Gradient check {'residual' if residual else 'plain'}: max absolute error {maxerr:.2e}")


def train(name, cfg, data):
    x,y,vx,vy,tx,ty=data
    model=MLP(cfg.hidden,cfg.residual)
    optimizer=Optimizer(cfg.optimizer,model.p)
    rng=np.random.default_rng(SEED)
    hist=[]
    best_val=float("inf")
    best=None
    best_epoch=0
    stale=0
    start=time.perf_counter()
    for ep in range(cfg.epochs):
        lr=cfg.lr*(0.85**ep if cfg.schedule else 1.)
        perm=rng.permutation(len(x))
        for begin in range(0,len(x),cfg.batch):
            ii=perm[begin:begin+cfg.batch]
            bx=x[ii]
            if cfg.augmentation: bx=shifted_images(bx,rng)
            grads=optimizer.gradients(model,bx,y[ii],cfg,rng)
            optimizer.step(model.p,grads,lr)
        tr_loss,tr_acc=model.evaluate(x,y)
        va_loss,va_acc=model.evaluate(vx,vy)
        hist.append({"epoch":ep+1,"lr":lr,"train_loss":tr_loss,"val_loss":va_loss,
                     "train_accuracy":tr_acc,"val_accuracy":va_acc})
        if cfg.early_stop:
            if va_loss<best_val-0.002:
                best_val=va_loss; best_epoch=ep+1; stale=0
                best={k:v.copy() for k,v in model.p.items()}
            else: stale+=1
            if stale>=cfg.patience: break
    elapsed=time.perf_counter()-start
    if cfg.early_stop and best is not None: model.p=best
    trl,tra=model.evaluate(x,y); vl,va=model.evaluate(vx,vy); tl,ta=model.evaluate(tx,ty)
    result={"experiment":name,"optimizer":cfg.optimizer,"initial_lr":cfg.lr,
            "lr_schedule":"exponential" if cfg.schedule else "constant",
            "dropout":cfg.dropout,"l2":cfg.l2,"augmentation":cfg.augmentation,
            "early_stop":cfg.early_stop,"residual":cfg.residual,"train_size":len(x),
            "parameters":model.count(),"epochs":len(hist),"evaluated_epoch":best_epoch if cfg.early_stop else len(hist),
            "train_loss":round(trl,6),"val_loss":round(vl,6),"test_loss":round(tl,6),
            "train_accuracy":round(tra,6),"val_accuracy":round(va,6),"test_accuracy":round(ta,6),
            "accuracy_gap":round(tra-va,6),"train_seconds":round(elapsed,3)}
    print(f"{name:25s} train={tra:.1%} val={va:.1%} test={ta:.1%} "
          f"gap={tra-va:+.1%} epochs={len(hist)} evaluated={result['evaluated_epoch']} "
          f"params={model.count()} time={elapsed:.2f}s",flush=True)
    return result,hist


def curves(histories, names, filename, out, title):
    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    for n in names:
        h=histories[n]; ep=[r["epoch"] for r in h]
        ax[0].plot(ep,[r["train_loss"] for r in h],label=n)
        ax[1].plot(ep,[r["val_loss"] for r in h],label=n)
    ax[0].set(title="Train cross-entropy",xlabel="Epoch",ylabel="Cross-entropy")
    ax[1].set(title="Validation cross-entropy",xlabel="Epoch",ylabel="Cross-entropy")
    ax[1].legend(fontsize=7)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out/filename,dpi=125); plt.close(fig)


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=HERE/".cache")
    p.add_argument("--output-dir",type=Path,default=HERE/"outputs")
    p.add_argument("--toy-only",action="store_true",help="Only run the offline toy gradient descent and MLP gradient checks.")
    args=p.parse_args()
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    print("Experiment 3 | DEL | AI-assisted reference implementation")
    print(f"Seed={SEED}; NumPy={np.__version__}; CPU; metrics from executed code.")
    finite_difference_check()
    rows=toy_gd(out)
    write_csv(out/"toy_gradient_descent.csv",rows)
    if args.toy_only: return
    data=fashion_splits(args.data_dir)
    x,y,vx,vy,tx,ty=data
    print(f"Fashion-MNIST sizes: train={len(y)} val={len(vy)} test={len(ty)}")
    print("Each split balanced across 10 classes; official train/validation disjoint; official test not used in training.")
    experiments=[]; histories={}
    def go(name,cfg,d=data):
        r,h=train(name,cfg,d)
        experiments.append(r); histories[name]=h
    for opt, lr in (("momentum",0.04),("nesterov",0.04),("adam",0.002),("rmsprop",0.001)):
        for sched in (False,True):
            go(f"{opt}_{'scheduled' if sched else 'constant'}",Config(optimizer=opt,lr=lr,schedule=sched))
    opt_names=list(histories)
    curves(histories,opt_names,"02_optimizers.png",out,"Controlled optimizer / LR schedule comparison")
    # Overfitting study: same tiny, balanced training set; identical model width,
    # initial seed and maximum epoch budget for all variants.
    ii=balanced_indices(y,20,SEED+8)
    small=(x[ii],y[ii],vx,vy,tx,ty)
    reg={"plain_overfit":{}, "dropout":{"dropout":0.5}, "l2":{"l2":0.005},
         "augmentation":{"augmentation":True},"early_stopping":{"early_stop":True}}
    for name,kw in reg.items(): go(name,Config(hidden=96,epochs=35,batch=32,lr=.002,**kw),small)
    curves(histories,list(reg),"03_regularization.png",out,"Regularization on deliberately small training subset")
    go("plain_mlp",Config(hidden=64,epochs=12))
    go("residual_mlp",Config(hidden=64,epochs=12,residual=True))
    curves(histories,["plain_mlp","residual_mlp"],"04_residual.png",out,"Plain and residual MLPs (matched trainable parameters)")
    write_csv(out/"metrics.csv",experiments)
    (out/"history.json").write_text(json.dumps(histories,indent=2)+"\n")
    print("Wrote numerical metrics, loss histories and 4 plots. Test metrics are descriptive, not used for model selection.")


if __name__ == "__main__": main()
