"""Download and load class-balanced Fashion-MNIST subsets from Zalando."""
import gzip
import hashlib
import struct
import re
import urllib.request
from pathlib import Path

import numpy as np

SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
MIRRORS = (
    SOURCE,
    "https://fashion-mnist.s3.eu-central-1.amazonaws.com/",
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
)
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
LABELS = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")


def md5(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def _fetch(url, dest):
    """Support ordinary downloads as well as HTTP 206 partial responses."""
    offset = 0
    total = None
    with Path(dest).open("wb") as dst:
        while total is None or offset < total:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as src:
                if src.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                         src.headers.get("Content-Range", ""))
                    if match is None:
                        raise IOError("Malformed HTTP Content-Range")
                    start, end, total_received = map(int, match.groups())
                    if start != offset or (total is not None and total_received != total):
                        raise IOError("Server did not honor range request")
                    total = total_received
                elif src.status == 200 and offset == 0:
                    while block := src.read(1024 * 1024):
                        dst.write(block)
                    return
                else:
                    raise IOError(f"Unexpected HTTP response {src.status}")
                written = 0
                while block := src.read(1024 * 1024):
                    dst.write(block)
                    written += len(block)
                if written != end - start + 1 or written == 0:
                    raise IOError("Incomplete range response")
                offset += written


def download(cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = cache / name
        if path.exists() and md5(path) == digest:
            continue
        tmp = cache / (name + ".download")
        errors = []
        for source in MIRRORS:
            try:
                print("Downloading", name, "from", source, flush=True)
                _fetch(source + name, tmp)
                if md5(tmp) != digest:
                    raise ValueError(f"Invalid MD5 for {name}")
                tmp.replace(path)
                break
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
            finally:
                if tmp.exists():
                    tmp.unlink()
        else:
            raise RuntimeError(f"Could not obtain verified {name}: {errors}")
    return cache


def _images(path):
    with gzip.open(path, "rb") as f:
        magic, n, h, w = struct.unpack(">IIII", f.read(16))
        if magic != 2051 or (h, w) != (28, 28):
            raise ValueError("Unexpected image IDX header")
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w)


def _labels(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError("Unexpected label IDX header")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        if len(labels) != n:
            raise ValueError("Unexpected number of labels")
        return labels


def _subset(x, y, total, seed):
    """Sample the same number per class from the official data split."""
    if total < 10 or total % 10:
        raise ValueError("Subset size must be positive and divisible by 10")
    rng = np.random.default_rng(seed)
    picks = np.concatenate([
        rng.choice(np.flatnonzero(y == c), total // 10, replace=False)
        for c in range(10)
    ])
    rng.shuffle(picks)
    return x[picks].astype(np.float32) / 255.0, y[picks].astype(np.int64)


def load_fashion(cache, n_train=2000, n_test=600, seed=42):
    cache = download(cache)
    train = _subset(_images(cache / "train-images-idx3-ubyte.gz"),
                    _labels(cache / "train-labels-idx1-ubyte.gz"), n_train, seed)
    test = _subset(_images(cache / "t10k-images-idx3-ubyte.gz"),
                   _labels(cache / "t10k-labels-idx1-ubyte.gz"), n_test, seed + 1)
    return train, test
