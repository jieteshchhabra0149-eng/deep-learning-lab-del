"""DEL program 4: CNN operators from scratch and real CIFAR-10 classification."""
import argparse,json,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from cifar_data import load_cifar10,DEFAULT_CACHE,REVISION

def convolution2d(image,kernel,stride=1,padding=0):
    """Cross-correlation, the convention used by CNN libraries."""
    if stride<1 or padding<0:raise ValueError("Invalid stride/padding")
    image=np.pad(np.asarray(image),padding);kernel=np.asarray(kernel)
    kh,kw=kernel.shape;h,w=image.shape
    oh,ow=(h-kh)//stride+1,(w-kw)//stride+1
    if oh<1 or ow<1:raise ValueError("Kernel exceeds padded dimensions")
    out=np.empty((oh,ow),dtype=np.result_type(image,kernel,float))
    for i in range(oh):
        for j in range(ow):
            patch=image[i*stride:i*stride+kh,j*stride:j*stride+kw]
            out[i,j]=np.sum(patch*kernel)
    return out

def max_pool2d(image,size=2,stride=2):
    image=np.asarray(image)
    if size<1 or stride<1 or min(image.shape)<size:raise ValueError("Invalid pooling dimensions")
    h,w=image.shape
    out=np.empty(((h-size)//stride+1,(w-size)//stride+1),dtype=image.dtype)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i,j]=image[i*stride:i*stride+size,j*stride:j*stride+size].max()
    return out

def num_demo(out):
    x=np.arange(1,26,dtype=np.float64).reshape(5,5)
    k=np.array([[1.,0.,-1.],[1.,0.,-1.],[1.,0.,-1.]])
    variants=[("3x3 s1 p0",k,1,0),("3x3 s1 p1",k,1,1),
        ("3x3 s2 p1",k,2,1),("2x2 s1 p0",np.array([[1.,0.],[0.,-1.]]),1,0)]
    arrays=[x];names=["Input"]
    for name,kernel,stride,pad in variants:
        result=convolution2d(x,kernel,stride,pad)
        expected=torch.nn.functional.conv2d(torch.tensor(x)[None,None],torch.tensor(kernel)[None,None],stride=stride,padding=pad)[0,0].numpy()
        np.testing.assert_allclose(result,expected)
        print(f"{name}: shape={result.shape}\n{result}")
        arrays.append(result);names.append(name)
    pooled=max_pool2d(x)
    expected=torch.nn.functional.max_pool2d(torch.tensor(x)[None,None],2,2)[0,0].numpy()
    np.testing.assert_allclose(pooled,expected)
    arrays.append(pooled);names.append("Max pool 2x2")
    print("Max pooling:",pooled,sep="\n")
    print("NumPy CNN operation agreement with PyTorch: PASS (five comparisons)")
    fig,axes=plt.subplots(2,3,figsize=(10,6),constrained_layout=True)
    for ax,arr,name in zip(axes.flat,arrays,names):
        im=ax.imshow(arr,cmap="viridis");ax.set_title(f"{name}\n{arr.shape}")
        fig.colorbar(im,ax=ax,shrink=.75)
    fig.savefig(out/"operations.png",dpi=120);plt.close(fig)

class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(3,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(24,48,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(48,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(64*4*4,10))
    def forward(self,x):return self.net(x)

def tensor_ds(data):
    x,y=data
    return TensorDataset(torch.from_numpy(x).permute(0,3,1,2).float()/127.5-1,torch.from_numpy(y).long())

def epoch(model,loader,criterion,device,optim=None):
    model.train(optim is not None);losses=correct=count=0
    with torch.set_grad_enabled(optim is not None):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if optim is not None:optim.zero_grad(set_to_none=True)
            pred=model(x);loss=criterion(pred,y)
            if optim is not None:loss.backward();optim.step()
            losses+=loss.item()*len(y);correct+=(pred.argmax(1)==y).sum().item();count+=len(y)
    return {"loss":losses/count,"accuracy":correct/count}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=DEFAULT_CACHE)
    p.add_argument("--output",type=Path,default=Path(__file__).parent/"results")
    p.add_argument("--train-size",type=int,default=2000);p.add_argument("--val-size",type=int,default=500)
    p.add_argument("--test-size",type=int,default=500);p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",default="cpu");p.add_argument("--operations-only",action="store_true")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);np.random.seed(a.seed);torch.set_num_threads(a.threads)
    num_demo(a.output)
    if a.operations_only:return
    splits=load_cifar10(a.train_size,a.val_size,a.test_size,a.seed,a.cache)
    print(f"Dataset: uoft-cs/cifar10, pinned revision {REVISION}")
    print("Train/validation/test sizes and class counts:")
    for tag,(_,y) in zip(("train","validation","test"),splits):print(tag,len(y),np.bincount(y,minlength=10))
    loaders=[DataLoader(tensor_ds(s),batch_size=64,shuffle=i==0,generator=torch.Generator().manual_seed(a.seed+i)) for i,s in enumerate(splits)]
    model=BasicCNN().to(a.device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    criterion=nn.CrossEntropyLoss();history=[];started=time.perf_counter()
    for i in range(a.epochs):
        tr=epoch(model,loaders[0],criterion,a.device,opt);va=epoch(model,loaders[1],criterion,a.device)
        history.append({"epoch":i+1,"train":tr,"validation":va})
        print(f"epoch {i+1}: train loss={tr['loss']:.4f}, accuracy={tr['accuracy']:.3f} | val loss={va['loss']:.4f}, accuracy={va['accuracy']:.3f}",flush=True)
    elapsed=time.perf_counter()-started;test=epoch(model,loaders[2],criterion,a.device)
    metrics={"dataset_revision":REVISION,"seed":a.seed,"train_samples":a.train_size,"validation_samples":a.val_size,
        "test_samples":a.test_size,"epochs":a.epochs,"device":a.device,"torch_version":torch.__version__,
        "parameters":sum(p.numel() for p in model.parameters()),"training_seconds":elapsed,"history":history,"test":test}
    print("Held-out test:",test,"parameters:",metrics["parameters"],"seconds:",round(elapsed,2))
    (a.output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
    for ax,key in zip(axes,("loss","accuracy")):
        for split in ("train","validation"):ax.plot(range(1,a.epochs+1),[r[split][key] for r in history],marker="o",label=split)
        ax.set(xlabel="Epoch",ylabel=key.capitalize(),title=key.capitalize());ax.legend();ax.grid(alpha=.25)
    fig.savefig(a.output/"learning_curves.png",dpi=120);plt.close(fig)
if __name__=="__main__":main()
