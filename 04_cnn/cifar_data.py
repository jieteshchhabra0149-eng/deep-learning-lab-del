"""Load small, stratified CIFAR-10 splits from Hugging Face Parquet files."""
import io, os, shutil
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
HUB = "https://huggingface.co/datasets/uoft-cs/cifar10"
CLASSES = ("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")
DEFAULT_CACHE = Path(os.environ.get("DEL_CIFAR_CACHE", Path.home() / ".cache" / "del-cifar10"))

def get_file(split, cache=DEFAULT_CACHE):
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    dest=cache/f"{split}.parquet"
    rows={"train":50000,"test":10000}[split]
    size={"train":119705255,"test":23940850}[split]
    if not dest.exists():
        url=f"{HUB}/resolve/{REVISION}/plain_text/{split}-00000-of-00001.parquet"
        partial=dest.with_suffix(".part")
        print(f"Downloading {url}",flush=True)
        try:
            partial.unlink(missing_ok=True)
            # Some proxies terminate large downloads early; resume the normal byte
            # transfer when supported, and verify pinned size plus Parquet footer.
            for attempt in range(5):
                offset=partial.stat().st_size if partial.exists() else 0
                if offset==size: break
                request=Request(url,headers={"Range":f"bytes={offset}-"} if offset else {})
                with urlopen(request,timeout=120) as response:
                    if offset and response.status==206:
                        if not response.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                            raise ValueError("Unexpected byte-range response")
                        mode="ab"
                    else:
                        mode="wb"
                    with partial.open(mode) as out: shutil.copyfileobj(response,out)
            if partial.stat().st_size!=size or pq.ParquetFile(partial).metadata.num_rows!=rows:
                raise ValueError("Incorrect pinned dataset size or row count")
            partial.replace(dest)
        except BaseException:
            partial.unlink(missing_ok=True);raise
    if dest.stat().st_size!=size or pq.ParquetFile(dest).metadata.num_rows!=rows: raise ValueError(f"Invalid {dest}")
    return dest

def class_indices(labels,count,seed,second_count=0):
    if count%10 or second_count%10 or count<10:
        raise ValueError("Subset sizes must be positive multiples of ten (second may be zero)")
    rng=np.random.default_rng(seed)
    first,second=[],[]
    for c in range(10):
        idx=rng.permutation(np.flatnonzero(labels==c));a,b=count//10,second_count//10
        if a+b>len(idx): raise ValueError("Not enough examples")
        first.extend(idx[:a]);second.extend(idx[a:a+b])
    return rng.permutation(first),rng.permutation(second).astype(np.int64)

def decode(table,labels,idx):
    vals=table["img"].take(idx.tolist()).to_pylist()
    images=np.stack([np.array(Image.open(io.BytesIO(v["bytes"])).convert("RGB"),dtype=np.uint8) for v in vals])
    return images,labels[idx]

def load_cifar10(train_size=2000,val_size=500,test_size=500,seed=42,cache=DEFAULT_CACHE):
    table=pq.read_table(get_file("train",cache),columns=["img","label"])
    labels=np.asarray(table["label"].to_pylist(),dtype=np.int64)
    tr,va=class_indices(labels,train_size,seed,val_size)
    assert not set(tr).intersection(va)
    train,valid=decode(table,labels,tr),decode(table,labels,va)
    del table
    table=pq.read_table(get_file("test",cache),columns=["img","label"])
    labels=np.asarray(table["label"].to_pylist(),dtype=np.int64)
    te,_=class_indices(labels,test_size,seed+1)
    return train,valid,decode(table,labels,te)
