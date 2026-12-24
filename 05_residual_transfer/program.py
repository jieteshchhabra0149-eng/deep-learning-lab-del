"""DEL program 5: controlled residual CNN comparison, pretrained transfer, Grad-CAM."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
import torchvision
from torchvision import transforms
from torchvision.models import squeezenet1_1,SqueezeNet1_1_Weights

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"04_cnn"))
from cifar_data import load_cifar10,DEFAULT_CACHE,REVISION,CLASSES

class Block(nn.Module):
    def __init__(self,channels,residual,bn=True):
        super().__init__()
        norm=lambda:nn.BatchNorm2d(channels) if bn else nn.Identity()
        self.layers=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,bias=not bn),norm(),
            nn.ReLU(),nn.Conv2d(channels,channels,3,padding=1,bias=not bn),norm())
        self.residual=residual
    def forward(self,x):
        y=self.layers(x)
        return torch.relu(y+x if self.residual else y)

class ExperimentCNN(nn.Module):
    def __init__(self,residual,bn=True):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.blocks=nn.Sequential(Block(24,residual,bn),Block(24,residual,bn),nn.MaxPool2d(2),
            Block(24,residual,bn),nn.AdaptiveAvgPool2d(1))
        self.head=nn.Linear(24,10)
    def forward(self,x):return self.head(self.blocks(self.stem(x)).flatten(1))

class Images(Dataset):
    def __init__(self,data,training=False,pretrained=False,augment=True):
        self.x,self.y=data;ops=[]
        if training and augment:ops += [transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip()]
        if pretrained:ops += [transforms.Resize((96,96),antialias=True),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        else:ops += [transforms.Normalize([.5]*3,[.5]*3)]
        self.transform=transforms.Compose(ops)
    def __len__(self):return len(self.y)
    def __getitem__(self,i):
        x=torch.from_numpy(self.x[i]).permute(2,0,1).float()/255
        return self.transform(x),torch.tensor(self.y[i],dtype=torch.long)

def loaders(data,seed,pretrained=False,augment=True):
    return [DataLoader(Images(s,training=(i==0),pretrained=pretrained,augment=augment),
        batch_size=32 if pretrained else 64,shuffle=(i==0),generator=torch.Generator().manual_seed(seed+i))
            for i,s in enumerate(data)]

def choose_balanced(data,n):
    x,y=data
    if n%10 or n>len(y) or n<10:raise ValueError("Transfer size must be positive multiple of ten <= split")
    idx=np.sort(np.concatenate([np.flatnonzero(y==c)[:n//10] for c in range(10)]))
    assert len(idx)==n
    return x[idx],y[idx]

def transfer_model(partial,weights_file=None):
    if weights_file:
        weights_file=Path(weights_file)
        sha=hashlib.sha256(weights_file.read_bytes()).hexdigest()
        if not sha.startswith("b8a52dc0"):raise ValueError("Pretrained weights fail official hash prefix")
        model=squeezenet1_1(weights=None)
        model.load_state_dict(torch.load(weights_file,map_location="cpu",weights_only=True))
    else:
        model=squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1)
    for p in model.features.parameters():p.requires_grad_(False)
    if partial:
        for p in model.features[-1].parameters():p.requires_grad_(True)
    model.classifier[1]=nn.Conv2d(512,10,kernel_size=1)
    nn.init.normal_(model.classifier[1].weight,mean=0.0,std=.01)
    nn.init.zeros_(model.classifier[1].bias)
    return model

def run_epoch(model,loader,device,optimizer=None,transfer=False):
    training=optimizer is not None;model.train(training)
    # SqueezeNet has no BN; the evaluation mode of features also makes the freeze explicit.
    if transfer:model.features.eval()
    loss_fn=nn.CrossEntropyLoss();count=correct=0;total=0.
    with torch.set_grad_enabled(training):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if training:optimizer.zero_grad(set_to_none=True)
            logits=model(x);loss=loss_fn(logits,y)
            if training:loss.backward();optimizer.step()
            count+=len(y);correct+=(logits.argmax(1)==y).sum().item();total+=loss.item()*len(y)
    return {"accuracy":correct/count,"loss":total/count}

def train_variant(name,model,loaders,epochs,device,transfer=False):
    model=model.to(device)
    trainable=[p for p in model.parameters() if p.requires_grad]
    if transfer:
        groups=[{"params":model.classifier.parameters(),"lr":.001}]
        unfrozen=[p for p in model.features.parameters() if p.requires_grad]
        if unfrozen:groups.append({"params":unfrozen,"lr":.0001})
        optim=torch.optim.Adam(groups)
    else:optim=torch.optim.Adam(trainable,lr=.001)
    history=[];begin=time.perf_counter()
    for i in range(epochs):
        tr=run_epoch(model,loaders[0],device,optim,transfer)
        va=run_epoch(model,loaders[1],device,transfer=transfer)
        history.append({"epoch":i+1,"train":tr,"validation":va})
        print(f"{name} epoch {i+1}: train acc={tr['accuracy']:.3f}, val acc={va['accuracy']:.3f}, val loss={va['loss']:.4f}",flush=True)
    elapsed=time.perf_counter()-begin
    te=run_epoch(model,loaders[2],device,transfer=transfer)
    result={"model":name,"epochs":epochs,"history":history,"test":te,
        "parameter_count":sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count":sum(p.numel() for p in trainable),"training_seconds":elapsed}
    print(name,"held-out:",te,"trainable params:",result["trainable_parameter_count"],"secs:",round(elapsed,2),flush=True)
    return model,result

def visualize(model,dataset,out,device):
    """Plot real final-layer feature maps and Grad-CAM for a predicted class."""
    model.eval();x,y=dataset[0];x=x[None].to(device).requires_grad_()
    model.zero_grad(set_to_none=True)
    feat=model.features(x);feat.retain_grad()
    logits=model.classifier(feat).flatten(1)
    pred=int(logits.argmax(1));logits[0,pred].backward()
    gradients=feat.grad
    assert gradients is not None and torch.isfinite(gradients).all()
    importance=gradients.mean(dim=(2,3),keepdim=True)
    cam=torch.relu((importance*feat).sum(dim=1,keepdim=True))
    cam=F.interpolate(cam,size=(96,96),mode="bilinear",align_corners=False)[0,0].detach().cpu().numpy()
    peak=float(cam.max())
    cam=cam/peak if peak>0 else cam
    maps=feat[0].detach().cpu().numpy()
    top=np.argsort(maps.var(axis=(1,2)))[-16:][::-1]
    fig,axes=plt.subplots(4,4,figsize=(8,8),constrained_layout=True)
    for ax,ch in zip(axes.flat,top):
        ax.imshow(maps[ch],cmap="viridis");ax.set_title(f"Channel {ch}");ax.set_axis_off()
    fig.suptitle("SqueezeNet final feature maps (top variance)")
    fig.savefig(out/"feature_maps.png",dpi=120);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4),constrained_layout=True)
    im=ax.imshow(cam,cmap="inferno",vmin=0,vmax=1);fig.colorbar(im,ax=ax)
    ax.set_title(f"Grad-CAM: predicted {CLASSES[pred]}\nTrue {CLASSES[int(y)]}; no source image redistributed")
    ax.set_axis_off();fig.savefig(out/"grad_cam.png",dpi=120);plt.close(fig)
    print(f"Grad-CAM: predicted={CLASSES[pred]}, true={CLASSES[int(y)]}, map peak before normalization={peak:.8g}")
    return {"predicted":CLASSES[pred],"true":CLASSES[int(y)],"feature_map_shape":list(maps.shape),
            "raw_gradcam_peak":peak,"finite_gradients":True}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=DEFAULT_CACHE);p.add_argument("--weights-file",type=Path)
    p.add_argument("--output",type=Path,default=Path(__file__).parent/"results")
    p.add_argument("--train-size",type=int,default=1200);p.add_argument("--val-size",type=int,default=300);p.add_argument("--test-size",type=int,default=300)
    p.add_argument("--transfer-train",type=int,default=500);p.add_argument("--transfer-val",type=int,default=200);p.add_argument("--transfer-test",type=int,default=200)
    p.add_argument("--epochs",type=int,default=3);p.add_argument("--transfer-epochs",type=int,default=3)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--threads",type=int,default=2);p.add_argument("--device",default="cpu")
    p.add_argument("--ablation",action="store_true",help="Optional plain/no BN/no augmentation combined baseline")
    p.add_argument("--skip-transfer",action="store_true",help="Run plain/residual only (explicit partial run)")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(a.threads)
    splits=load_cifar10(a.train_size,a.val_size,a.test_size,a.seed,a.cache)
    print(f"Dataset revision {REVISION}; CNN train/val/test {[len(s[1]) for s in splits]}")
    results=[]
    choices=[("plain_bn_aug",False,True,True),("residual_bn_aug",True,True,True)]
    if a.ablation:choices.append(("plain_no_bn_no_aug",False,False,False))
    for name,res,bn,aug in choices:
        torch.manual_seed(a.seed);np.random.seed(a.seed)
        model=ExperimentCNN(res,bn)
        _,m=train_variant(name,model,loaders(splits,a.seed,augment=aug),a.epochs,a.device);results.append(m)
    report={"dataset_revision":REVISION,"device":a.device,"seed":a.seed,"torch_version":torch.__version__,
        "torchvision_version":torchvision.__version__,"cnn_split_sizes":[len(s[1]) for s in splits],"cnn_results":results}
    (a.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    if not a.skip_transfer:
        tr=tuple(choose_balanced(s,n) for s,n in zip(splits,(a.transfer_train,a.transfer_val,a.transfer_test)))
        print(f"Transfer train/val/test {[len(s[1]) for s in tr]}; ImageNet-1K SqueezeNet1.1 weights")
        transfer_results=[]
        for name,partial in [("squeezenet_frozen",False),("squeezenet_partial_finetune",True)]:
            torch.manual_seed(a.seed);np.random.seed(a.seed)
            model=transfer_model(partial,a.weights_file)
            ls=loaders(tr,a.seed,pretrained=True)
            model,m=train_variant(name,model,ls,a.transfer_epochs,a.device,True);transfer_results.append(m)
        report.update({"transfer_split_sizes":[len(s[1]) for s in tr],"weights":"SqueezeNet1_1_Weights.IMAGENET1K_V1",
            "transfer_results":transfer_results,"gradcam":visualize(model,ls[2].dataset,a.output,a.device)})
        results = results + transfer_results
    (a.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,models,title in [(axes[0],results[:len(choices)],"Plain vs residual"),(axes[1],results[len(choices):],"Frozen vs fine-tuned")]:
        if not models:ax.text(.5,.5,"Transfer not run",ha="center");continue
        ax.bar(range(len(models)),[r["test"]["accuracy"] for r in models])
        ax.set_xticks(range(len(models)),[r["model"].replace("_","\n") for r in models],fontsize=8)
        ax.set(title=title,ylabel="Held-out accuracy",ylim=(0,1));ax.grid(axis="y",alpha=.3)
    fig.savefig(a.output/"comparison.png",dpi=120);plt.close(fig)
if __name__=="__main__":main()
