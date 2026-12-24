"""NumPy multilayer perceptron: XOR, gradient checks and Fashion-MNIST."""
import argparse
import gzip
from pathlib import Path
import struct
import urllib.request
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_URL = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
FILES = ['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz',
         't10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']
CLASS_NAMES = ['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']


def load_idx(path):
    with gzip.open(path,'rb') as f:
        zero1,zero2,typ,ndim=struct.unpack('4B',f.read(4))
        if (zero1,zero2,typ)!=(0,0,8) or ndim not in (1,3):
            raise ValueError(f'Unexpected IDX header: {path}')
        shape=struct.unpack('>'+'I'*ndim,f.read(4*ndim))
        arr=np.frombuffer(f.read(),dtype=np.uint8)
    if arr.size!=np.prod(shape):
        raise ValueError(f'Incomplete dataset: {path}')
    return arr.reshape(shape)


def fashion(cache):
    cache.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        p=cache/name
        if not p.exists():
            print('Downloading',name,flush=True)
            tmp=cache/(name+'.partial')
            urllib.request.urlretrieve(BASE_URL+name,tmp)
            tmp.rename(p)
    x,y,xt,yt=[load_idx(cache/n) for n in FILES]
    assert x.shape==(60000,28,28) and xt.shape==(10000,28,28)
    assert y.shape==(60000,) and yt.shape==(10000,)
    return x,y,xt,yt


def balanced_indices(y,num_per_class,rng):
    selected=np.concatenate([rng.choice(np.flatnonzero(y==c),num_per_class,replace=False)
                             for c in range(10)])
    rng.shuffle(selected)
    return selected


class Perceptron:
    def __init__(self,n_features):
        self.w=np.zeros(n_features)
        self.b=0.
    def predict(self,x):
        return (np.asarray(x)@self.w+self.b>=0).astype(int)
    def fit(self,x,y,epochs=100,lr=.1):
        for _ in range(epochs):
            for xi,yi in zip(x,y):
                error=int(yi)-int(self.predict(xi))
                self.w+=lr*error*xi
                self.b+=lr*error


class MLP:
    """One hidden layer, softmax output, multiclass cross-entropy loss."""
    def __init__(self, sizes, activation='relu', init='he', seed=7, dtype=np.float32):
        d,h,k=sizes
        self.act=activation
        rng=np.random.default_rng(seed)
        def weight(nin,nout):
            if init=='zero': return np.zeros((nin,nout),dtype=dtype)
            scale={'random':.01,'xavier':np.sqrt(2/(nin+nout)),'he':np.sqrt(2/nin)}[init]
            return (rng.standard_normal((nin,nout))*scale).astype(dtype)
        self.params={'w1':weight(d,h),'b1':np.zeros(h,dtype=dtype),
                     'w2':weight(h,k),'b2':np.zeros(k,dtype=dtype)}
    def forward(self,x):
        p=self.params
        z=x@p['w1']+p['b1']
        h=np.tanh(z) if self.act=='tanh' else np.maximum(z,0)
        logits=h@p['w2']+p['b2']
        shifted=logits-logits.max(axis=1,keepdims=True)
        logp=shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))
        return z,h,logp
    def loss_grad(self,x,y):
        z,h,logp=self.forward(x)
        n=len(y)
        loss=-logp[np.arange(n),y].mean()
        # derivative d(L)/d(logits) = (softmax - one-hot labels)/batch size
        deltas=np.exp(logp)
        deltas[np.arange(n),y]-=1
        deltas/=n
        dh=deltas@self.params['w2'].T
        dz=dh*(1-h*h if self.act=='tanh' else (z>0))
        g={'w2':h.T@deltas,'b2':deltas.sum(axis=0),
           'w1':x.T@dz,'b1':dz.sum(axis=0)}
        return float(loss),g
    def step(self,x,y,lr):
        loss,g=self.loss_grad(x,y)
        for key in self.params:
            self.params[key]-=lr*g[key]
        return loss
    def evaluate(self,x,y):
        _,_,logp=self.forward(x)
        pred=logp.argmax(axis=1)
        return float(-logp[np.arange(len(y)),y].mean()),float(np.mean(pred==y))
    def predict(self,x):
        return self.forward(x)[2].argmax(axis=1)


def gradient_check():
    """Compare every analytic partial derivative to centered finite differences."""
    m=MLP((2,3,2),activation='tanh',init='xavier',dtype=np.float64)
    x=np.array([[.15,-.3],[.2,.7],[-.1,.4]])
    y=np.array([0,1,0])
    _, analytical=m.loss_grad(x,y)
    eps=1e-5
    errors=[]
    for key,p in m.params.items():
        for idx in np.ndindex(p.shape):
            orig=p[idx]
            p[idx]=orig+eps
            loss_p=m.evaluate(x,y)[0]
            p[idx]=orig-eps
            loss_m=m.evaluate(x,y)[0]
            p[idx]=orig
            numeric=(loss_p-loss_m)/(2*eps)
            errors.append(abs(numeric-analytical[key][idx]))
    return len(errors),max(errors)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).parent/'.cache')
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).parent/'outputs')
    parser.add_argument('--epochs',type=int,default=10)
    args=parser.parse_args()
    if args.epochs<1: parser.error('--epochs must be positive')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    out=args.output_dir; lines=[]
    def log(message):
        print(message,flush=True); lines.append(str(message))
    x=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=np.float64)
    xor=np.array([0,1,1,0]); and_y=np.array([0,0,0,1])
    p=Perceptron(2); p.fit(x,and_y)
    log(f'Perceptron AND: truth={and_y.tolist()}, pred={p.predict(x).tolist()}, accuracy={np.mean(p.predict(x)==and_y):.4f}')
    p=Perceptron(2); p.fit(x,xor)
    log(f'Perceptron XOR: truth={xor.tolist()}, pred={p.predict(x).tolist()}, accuracy={np.mean(p.predict(x)==xor):.4f}')
    log('XOR is not linearly separable; one linear decision boundary cannot solve it.')
    n,err=gradient_check()
    log(f'Finite differences: checked {n} parameters; max absolute gradient error={err:.3e}')
    assert err<1e-7
    mlp=MLP((2,8,2),activation='tanh',init='xavier',seed=7,dtype=np.float64)
    xor_loss=[mlp.step(x,xor,.2) for _ in range(1800)]
    log(f'Hidden-layer MLP XOR: loss={xor_loss[-1]:.6f}, predictions={mlp.predict(x).tolist()}, accuracy={np.mean(mlp.predict(x)==xor):.4f}')
    assert np.array_equal(mlp.predict(x),xor)
    fig, ax=plt.subplots(figsize=(6,3.5))
    ax.plot(xor_loss); ax.set(title='NumPy MLP learns XOR',xlabel='Training step',ylabel='Cross entropy'); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out/'xor_loss.png',dpi=105); plt.close(fig)

    x,y,xt,yt=fashion(args.data_dir)
    rng=np.random.default_rng(7)
    chosen=balanced_indices(y,600,rng)
    # Separate each class into deterministic disjoint training and validation sets.
    train_idx=np.concatenate([chosen[y[chosen]==c][:500] for c in range(10)])
    val_idx=np.concatenate([chosen[y[chosen]==c][500:] for c in range(10)])
    test_idx=balanced_indices(yt,200,rng)
    assert not np.intersect1d(train_idx,val_idx).size
    def norm(a): return a.reshape(-1,784).astype(np.float32)/255
    X,Y=norm(x[train_idx]),y[train_idx].astype(np.int64)
    V,VY=norm(x[val_idx]),y[val_idx].astype(np.int64)
    T,TY=norm(xt[test_idx]),yt[test_idx].astype(np.int64)
    log(f'\nActual Fashion-MNIST: balanced train={len(Y)}, validation={len(VY)}, held-out test={len(TY)}; 10 classes.')
    log(f'Architecture: 784 -> 64 ReLU -> 10 softmax; minibatch 128, epochs={args.epochs}, learning rate=0.12, seed=7.')
    models={}; histories={}
    for init in ['zero','random','xavier','he']:
        model=MLP((784,64,10),activation='relu',init=init,seed=7)
        rng_train=np.random.default_rng(42)
        hist=[]
        for epoch in range(args.epochs):
            order=rng_train.permutation(len(Y))
            for start in range(0,len(Y),128):
                idx=order[start:start+128]
                model.step(X[idx],Y[idx],.12)
            tl,ta=model.evaluate(X,Y); vl,va=model.evaluate(V,VY)
            hist.append((tl,ta,vl,va))
        models[init]=model; histories[init]=np.array(hist)
        log(f'{init:7s} final train loss={tl:.4f}, train acc={ta:.4f}, val loss={vl:.4f}, val acc={va:.4f}')
    # Select best initializer by validation set only. Evaluate test once.
    best=max(histories,key=lambda k:histories[k][-1,3])
    test_loss,test_acc=models[best].evaluate(T,TY)
    log(f'Best final validation accuracy initializer: {best}')
    log(f'Held-out test (selected model only): loss={test_loss:.4f}, accuracy={test_acc:.4f}')
    pred=models[best].predict(T)
    confusion=np.zeros((10,10),dtype=int)
    np.add.at(confusion,(TY,pred),1)
    log('Confusion matrix (rows true labels, columns predicted):\n'+str(confusion))
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for init,h in histories.items():
        ax[0].plot(np.arange(1,len(h)+1),h[:,0],marker='.',label=init)
        ax[1].plot(np.arange(1,len(h)+1),h[:,3],marker='.',label=init)
    ax[0].set(title='Training loss',xlabel='Epoch',ylabel='Cross entropy')
    ax[1].set(title='Validation accuracy',xlabel='Epoch',ylabel='Accuracy')
    for axis in ax: axis.legend(fontsize=8);axis.grid(alpha=.3)
    fig.tight_layout();fig.savefig(out/'initialization_comparison.png',dpi=105);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(confusion,cmap='Blues')
    ax.set(xticks=np.arange(10),yticks=np.arange(10),xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,xlabel='Predicted',ylabel='True',title=f'Fashion-MNIST confusion matrix ({best})')
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right',fontsize=8)
    plt.setp(ax.get_yticklabels(),fontsize=8)
    for i in range(10):
        for j in range(10):ax.text(j,i,confusion[i,j],ha='center',va='center',fontsize=7,color='white' if confusion[i,j]>100 else 'black')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=105);plt.close(fig)
    (out/'output.txt').write_text('\n'.join(lines)+'\n')


if __name__=='__main__': main()
