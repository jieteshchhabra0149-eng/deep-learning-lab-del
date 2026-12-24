"""AI-assisted reference: SimpleRNN, LSTM, GRU, memory, gradients, sentiment."""
import argparse
from pathlib import Path
from collections import Counter
import re
import zipfile
import urllib.request
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL="https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"

def seed():
    torch.manual_seed(42)
    np.random.seed(42)

def macro_f1(true,pred,classes=2):
    scores=[]
    for k in range(classes):
        tp=((true==k)&(pred==k)).sum()
        fp=((true!=k)&(pred==k)).sum()
        fn=((true==k)&(pred!=k)).sum()
        scores.append(2*tp/max(int(2*tp+fp+fn),1))
    return float(np.mean(scores))

class MemoryModel(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.rnn={"SimpleRNN":nn.RNN,"LSTM":nn.LSTM,"GRU":nn.GRU}[kind](2,24,batch_first=True)
        self.head=nn.Linear(24,2)
    def forward(self,x):
        state=self.rnn(x)[1]
        h=state[0] if isinstance(state,tuple) else state
        return self.head(h[-1])

def memory_dataset(n,seed_num):
    rng=np.random.default_rng(seed_num); y=rng.integers(0,2,n)
    # First timestep holds answer; remaining timesteps are independent noise.
    a=rng.normal(0,.16,(n,20,2)).astype(np.float32)
    a[:,0,0]=2*y-1
    a[:,0,1]=1       # marker only at first position
    return TensorDataset(torch.tensor(a),torch.tensor(y,dtype=torch.long))

def gradient_demo():
    # Linear recurrence h[t]=a*h[t-1] isolates the repeated Jacobian effect.
    lengths=[1,5,10,20,30,40]
    curves={}
    print("\nGradient propagation: dh_T/dh_0 (isolated scalar linear recurrence)")
    for a in (.5,1.,1.5):
        vals=[]
        for length in lengths:
            h0=torch.tensor(1.,requires_grad=True)
            h=h0
            for _ in range(length): h=a*h
            h.backward()
            raw=h0.grad.item()
            vals.append(abs(raw))
        curves[a]=vals
        print(f"recurrent weight {a}: gradient magnitudes {['%.3g'%x for x in vals]}")
    # Real parameter gradient and clipping using torch's clip_grad_norm_.
    a=nn.Parameter(torch.tensor(1.5)); h=torch.tensor(1.)
    for _ in range(30): h=h*a
    h.backward()
    raw=a.grad.norm().item(); nn.utils.clip_grad_norm_([a],max_norm=1.)
    print(f"Exploding parameter gradient: before clipping={raw:.3g}, after clipping={a.grad.norm().item():.3g}")
    fig,ax=plt.subplots(figsize=(6,4))
    for a,vals in curves.items():
        ax.semilogy(lengths,vals,marker="o",label=f"a={a}")
    ax.set(xlabel="Sequence length",ylabel="Absolute gradient",title="Vanishing / exploding repeated Jacobians")
    ax.legend(); fig.tight_layout()
    return fig

def evaluate_memory(model,loader):
    y,p=[],[]; model.eval()
    with torch.no_grad():
        for x,label in loader:
            y.extend(label.tolist()); p.extend(model(x).argmax(1).tolist())
    return float(np.mean(np.array(y)==np.array(p)))

def memory_experiment(epochs):
    data=memory_dataset(1200,0); test=DataLoader(memory_dataset(400,1),batch_size=64)
    results=[]
    for kind in ("SimpleRNN","LSTM","GRU"):
        seed(); model=MemoryModel(kind)
        loader=DataLoader(data,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(42))
        optimizer=torch.optim.Adam(model.parameters(),lr=.006); start=time.perf_counter(); losses=[]
        for epoch in range(epochs):
            model.train(); total=0
            for x,y in loader:
                optimizer.zero_grad(); loss=nn.functional.cross_entropy(model(x),y); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step(); total+=loss.item()*len(x)
            losses.append(total/len(data))
        duration=time.perf_counter()-start
        acc=evaluate_memory(model,test)
        count=sum(p.numel() for p in model.parameters())
        print(f"{kind:10} params={count:5} train_s={duration:.2f} test_acc={acc:.3f} final_loss={losses[-1]:.4f}")
        results.append((kind,acc,count,duration,losses))
    return results

def load_sentiment(path):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve(URL,path)
    rows=[]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.startswith("sentiment labelled sentences/") or not name.endswith("_labelled.txt"):
                continue
            parts=[]
            for line in z.read(name).decode("utf-8").splitlines():
                # IMDb contains a sentence with embedded line breaks; accumulate
                # until the tab followed by the binary class label.
                line=line.strip()
                if not line: continue
                parts.append(line)
                if re.search(r"\t[01]$",line):
                    text,label=" ".join(parts).rsplit("\t",1)
                    rows.append((text,int(label)))
                    parts=[]
            if parts:
                raise ValueError(f"Unterminated labelled row in {name}")
    unique={}
    conflicts=set()
    for t,y in rows:
        key=" ".join(t.lower().split())
        if key in unique and unique[key][1]!=y:
            conflicts.add(key)
        unique.setdefault(key,(t,y))
    deduplicated=[row for key,row in unique.items() if key not in conflicts]
    print(f"Raw sentiment rows: {len(rows)}; unique unambiguous normalized sentences: {len(deduplicated)}")
    return deduplicated

def tokens(s):
    return re.findall(r"[\w']+|[^\w\s]",s.lower())

def prepare(rows):
    # Stratified split, vocabulary built ONLY from training data.
    rng=np.random.default_rng(42)
    train,validation,test=[],[],[]
    for c in (0,1):
        subset=[(text,y) for text,y in rows if y==c]; inds=rng.permutation(len(subset))
        n=len(inds); train.extend(subset[i] for i in inds[:int(.7*n)])
        validation.extend(subset[i] for i in inds[int(.7*n):int(.85*n)])
        test.extend(subset[i] for i in inds[int(.85*n):])
    counts=Counter(t for text,y in train for t in tokens(text))
    vocab={t:i+2 for i,(t,_) in enumerate(counts.most_common(3500))}
    def encode(split):
        return [(torch.tensor([vocab.get(t,1) for t in tokens(s)[:64]] or [1],dtype=torch.long),y)
                for s,y in split]
    return encode(train),encode(validation),encode(test),len(vocab)+2

def collate(rows):
    seq,y=zip(*rows)
    lengths=torch.tensor([len(s) for s in seq],dtype=torch.long)
    return pad_sequence(seq,batch_first=True,padding_value=0),lengths,torch.tensor(y,dtype=torch.long)

class SentimentModel(nn.Module):
    def __init__(self,vocab,layers=1,bidirectional=False):
        super().__init__()
        self.emb=nn.Embedding(vocab,32,padding_idx=0)
        self.rnn=nn.GRU(32,32,num_layers=layers,bidirectional=bidirectional,batch_first=True,
                        dropout=.15 if layers>1 else 0)
        self.bi=bidirectional
        self.head=nn.Linear(32*(2 if bidirectional else 1),2)
    def forward(self,x,lengths):
        # pack_padded_sequence is a true padding mask: recurrent steps skip padding.
        packed=pack_padded_sequence(self.emb(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.rnn(packed)
        h=torch.cat((h[-2],h[-1]),dim=1) if self.bi else h[-1]
        return self.head(h)

def score(model,loader):
    y,p=[],[]; model.eval()
    with torch.no_grad():
        for x,lengths,label in loader:
            y.extend(label.tolist()); p.extend(model(x,lengths).argmax(1).tolist())
    y=np.array(y); p=np.array(p)
    return float((y==p).mean()),macro_f1(y,p)

def sentiment_experiment(path,epochs):
    rows=load_sentiment(path)
    train,val,test,vocab=prepare(rows)
    print(f"UCI sentiment-labelled sentences: {len(rows)} rows; train={len(train)} validation={len(val)} test={len(test)}; vocabulary={vocab}")
    val_loader=DataLoader(val,batch_size=64,collate_fn=collate)
    test_loader=DataLoader(test,batch_size=64,collate_fn=collate)
    results=[]
    for name,layers,bi in [("Single GRU",1,False),("Stacked GRU",2,False),("Bidirectional GRU",1,True)]:
        seed(); model=SentimentModel(vocab,layers,bi)
        train_loader=DataLoader(train,batch_size=64,shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(42))
        optimizer=torch.optim.Adam(model.parameters(),lr=.003); best_val=-1.; best=None
        start=time.perf_counter()
        for ep in range(epochs):
            model.train()
            for x,lengths,y in train_loader:
                optimizer.zero_grad(); loss=nn.functional.cross_entropy(model(x,lengths),y)
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
            va,_=score(model,val_loader)
            if va>best_val:
                best_val=va; best={k:v.detach().clone() for k,v in model.state_dict().items()}
        seconds=time.perf_counter()-start
        model.load_state_dict(best)
        # Test padding invariance on a single actual evaluation example.
        x,lengths,y=next(iter(test_loader)); model.eval()
        with torch.no_grad():
            diff=(model(x,lengths)-model(nn.functional.pad(x,(0,5)),lengths)).abs().max().item()
        assert diff<1e-5
        acc,f1=score(model,test_loader); count=sum(p.numel() for p in model.parameters())
        print(f"{name:20} params={count:6} train_s={seconds:.2f} validation_acc={best_val:.3f} test_acc={acc:.3f} macro_F1={f1:.3f} padding_invariance_diff={diff:.2e}")
        results.append((name,acc,count,seconds,f1))
    return results

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=Path(__file__).parent/"data"/"sentiment.zip")
    ap.add_argument("--output",type=Path,default=Path(__file__).parent/"outputs")
    ap.add_argument("--memory-epochs",type=int,default=12); ap.add_argument("--sentiment-epochs",type=int,default=5)
    args=ap.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1); seed()
    print("Device: CPU; torch",torch.__version__)
    fig=gradient_demo(); fig.savefig(args.output/"gradient_propagation.png",dpi=140); plt.close(fig)
    print("\nSynthetic delayed-bit memory task (held-out examples)")
    memory=memory_experiment(args.memory_epochs)
    fig,ax=plt.subplots(figsize=(7,4))
    for name,acc,count,seconds,loss in memory: ax.plot(range(1,len(loss)+1),loss,label=name)
    ax.set(xlabel="Epoch",ylabel="Training cross entropy",title="Delayed-bit memory task"); ax.legend(); fig.tight_layout(); fig.savefig(args.output/"memory_curves.png",dpi=140); plt.close(fig)
    print("\nReal sentiment classification, masked padded sequences")
    sent=sentiment_experiment(args.data,args.sentiment_epochs)
    fig,ax=plt.subplots(figsize=(8,4))
    labels=[x[0] for x in sent]; pos=np.arange(len(labels))
    ax.bar(pos-.18,[x[1] for x in sent],width=.36,label="Accuracy")
    ax.bar(pos+.18,[x[4] for x in sent],width=.36,label="Macro-F1")
    ax.set(xticks=pos,xticklabels=labels,ylim=(0,1),ylabel="Held-out score",title="Sentiment comparison")
    ax.legend(); fig.tight_layout(); fig.savefig(args.output/"sentiment_results.png",dpi=140); plt.close(fig)

if __name__=="__main__": main()
