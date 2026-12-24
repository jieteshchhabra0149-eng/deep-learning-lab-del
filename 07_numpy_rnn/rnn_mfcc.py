"""AI-assisted reference implementation: NumPy BPTT and spoken digit classification."""
import argparse
from pathlib import Path
import zipfile
import urllib.request
import numpy as np
from scipy.io import wavfile
from scipy.fft import dct
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL = "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1"

def mfcc(samples, rate, frames=24, ncoef=13):
    """Pre-emphasis, Hann-window spectrum, mel triangles, log energies, DCT."""
    x = samples.astype(np.float64)
    x /= max(np.max(np.abs(x)), 1)
    x = np.r_[x[0], x[1:]-0.97*x[:-1]]
    win, hop, nfft = int(rate*.025), int(rate*.010), 512
    n = max(1, int(np.ceil((len(x)-win)/hop))+1)
    x = np.pad(x, (0,max(0,(n-1)*hop+win-len(x))))
    f = np.stack([x[i*hop:i*hop+win]*np.hanning(win) for i in range(n)])
    power = np.abs(np.fft.rfft(f,nfft))**2/nfft
    mel = lambda hz: 2595*np.log10(1+hz/700)
    hz = lambda m: 700*(10**(m/2595)-1)
    centers = hz(np.linspace(mel(0),mel(rate/2),28))
    freq = np.fft.rfftfreq(nfft,1/rate)
    bank = np.stack([np.maximum(0,np.minimum((freq-a)/(b-a),(c-freq)/(c-b)))
                     for a,b,c in zip(centers,centers[1:],centers[2:])],axis=1)
    coef = dct(np.log(np.maximum(power@bank,1e-10)),axis=1,norm="ortho")[:,:ncoef]
    # Resample MFCC time axis for a fixed-length sequence; no hidden padding labels.
    return np.stack([np.interp(np.linspace(0,n-1,frames),np.arange(n),coef[:,i])
                     for i in range(ncoef)],axis=1)

def load(path):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve(URL,path)
    samples, labels, speakers = [], [], []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if "/recordings/" not in name or not name.endswith(".wav"):
                continue
            digit,speaker,_=Path(name).stem.split("_")
            rate,wav=wavfile.read(io.BytesIO(archive.read(name)))
            samples.append(mfcc(wav,rate))
            labels.append(int(digit)); speakers.append(speaker)
    return np.array(samples),np.array(labels),np.array(speakers)

class RNN:
    def __init__(self, dim, hidden, classes, seed=42):
        rng=np.random.default_rng(seed)
        self.params={"Wx":rng.normal(0,1/np.sqrt(dim), (dim,hidden)),
                     "Wh":rng.normal(0,.7/np.sqrt(hidden),(hidden,hidden)),
                     "bh":np.zeros(hidden),
                     "Wy":rng.normal(0,1/np.sqrt(hidden),(hidden,classes)),
                     "by":np.zeros(classes)}
    def forward(self,x):
        p=self.params
        h=np.zeros((len(x),x.shape[1]+1,len(p["bh"])))
        for t in range(x.shape[1]):
            h[:,t+1]=np.tanh(x[:,t]@p["Wx"]+h[:,t]@p["Wh"]+p["bh"])
        # Mean-pool recurrent hidden states for utterance classification.
        pooled=h[:,1:].mean(axis=1)
        logits=pooled@p["Wy"]+p["by"]
        z=logits-logits.max(axis=1,keepdims=True)
        probs=np.exp(z); probs/=probs.sum(axis=1,keepdims=True)
        return probs,h
    def loss_grad(self,x,y):
        p=self.params
        pr,h=self.forward(x)
        loss=-np.log(pr[np.arange(len(x)),y]+1e-15).mean()
        d=pr.copy(); d[np.arange(len(x)),y]-=1; d/=len(x)
        g={k:np.zeros_like(v) for k,v in p.items()}
        g["Wy"]=h[:,1:].mean(axis=1).T@d; g["by"]=d.sum(axis=0)
        direct=d@p["Wy"].T/x.shape[1]
        dh=np.zeros_like(direct)
        for t in reversed(range(x.shape[1])):
            da=(dh+direct)*(1-h[:,t+1]**2)
            g["Wx"]+=x[:,t].T@da
            g["Wh"]+=h[:,t].T@da
            g["bh"]+=da.sum(axis=0)
            dh=da@p["Wh"].T
        return loss,g
    def check_grad(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(2,4,self.params["Wx"].shape[0])); y=np.array([0,1])
        _,grads=self.loss_grad(x,y)
        worst=0.0
        for key,a in self.params.items():
            err=0.
            for idx in np.ndindex(a.shape):
                old=a[idx]; eps=1e-5
                a[idx]=old+eps; plus=self.loss_grad(x,y)[0]
                a[idx]=old-eps; minus=self.loss_grad(x,y)[0]
                a[idx]=old
                err=max(err,abs((plus-minus)/(2*eps)-grads[key][idx]))
            print(f"Gradient check {key}: maximum absolute difference {err:.3e}")
            worst=max(worst,err)
        assert worst<1e-6
        return worst

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=Path(__file__).parent/"data"/"fsdd.zip")
    ap.add_argument("--output",type=Path,default=Path(__file__).parent/"outputs")
    ap.add_argument("--epochs",type=int,default=35)
    args=ap.parse_args(); out=args.output; out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    tiny=RNN(3,4,2); tiny.check_grad()
    x,y,speaker=load(args.data)
    print("Dataset:",x.shape,"speakers",sorted(set(speaker)))
    # Test speaker held out completely; validation speaker separate.
    speakers=sorted(set(speaker)); test=speaker==speakers[-1]; val=speaker==speakers[-2]; train=~(test|val)
    print("Train speakers:",speakers[:-2],"Validation:",speakers[-2],"Test:",speakers[-1])
    print("Split shapes:",train.sum(),val.sum(),test.sum())
    mu=x[train].mean(axis=(0,1)); std=x[train].std(axis=(0,1))+1e-6
    x=(x-mu)/std
    X,Y=x[train],y[train]; model=RNN(X.shape[-1],48,10); p=model.params
    m={k:np.zeros_like(v) for k,v in p.items()}; v={k:np.zeros_like(v) for k,v in p.items()}
    losses=[]; val_acc=[]; best=-1.; best_params=None; step=0
    for epoch in range(1,args.epochs+1):
        order=rng.permutation(len(X)); sums=0.
        for start in range(0,len(X),64):
            idx=order[start:start+64]; loss,g=model.loss_grad(X[idx],Y[idx]); sums+=loss*len(idx); step+=1
            norm=np.sqrt(sum(np.sum(a*a) for a in g.values())); scale=min(1,5/(norm+1e-12))
            for k in p:
                z=g[k]*scale
                m[k]=.9*m[k]+.1*z; v[k]=.999*v[k]+.001*z*z
                p[k]-=.004*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        acc=(model.forward(x[val])[0].argmax(1)==y[val]).mean()
        losses.append(sums/len(X)); val_acc.append(acc)
        if acc>best:
            best=acc; best_params={k:a.copy() for k,a in p.items()}
        if epoch==1 or epoch%5==0 or epoch==args.epochs:
            print(f"epoch {epoch:2}: train loss={losses[-1]:.4f}; validation accuracy={acc:.3f}")
    model.params=best_params
    pr,h=model.forward(x[test]); pred=pr.argmax(1)
    acc=(pred==y[test]).mean(); print(f"Best validation {best:.3f}; held-out speaker test accuracy={acc:.3f}")
    cm=np.zeros((10,10),int); np.add.at(cm,(y[test],pred),1)
    print("Confusion matrix (rows true, columns predicted):\n",cm)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].plot(losses); ax[0].set(title="Training cross entropy",xlabel="Epoch",ylabel="Loss")
    ax[1].plot(val_acc); ax[1].set(title="Validation speaker accuracy",xlabel="Epoch",ylabel="Accuracy",ylim=(0,1))
    fig.tight_layout(); fig.savefig(out/"learning_curves.png",dpi=130); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    im=ax.imshow(h[0,1:].T,aspect="auto",vmin=-1,vmax=1,cmap="coolwarm")
    ax.set(title=f"Hidden state evolution: true {y[test][0]}, predicted {pred[0]}",xlabel="MFCC time step",ylabel="Hidden unit")
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/"hidden_state.png",dpi=130); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm,cmap="Blues"); ax.set(title="Held-out speaker confusion matrix",xlabel="Predicted digit",ylabel="True digit",xticks=range(10),yticks=range(10))
    for i in range(10):
        for j in range(10):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=7)
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=130); plt.close(fig)

if __name__=="__main__": main()
