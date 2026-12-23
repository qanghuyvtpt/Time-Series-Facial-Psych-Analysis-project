"""Training helpers for the two research stages."""
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.data import FER2013, VideoWindows
from src.models import AdaptiveResNet50, TemporalLSTM


def save(model, path, **meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def train_fer(csv, output, epochs=20, batch_size=32, lr=1e-4, device="cpu"):
    data = FER2013(csv)
    nv = max(1, len(data)//5)
    train, val = random_split(data, [len(data)-nv, nv], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size)
    # The previous FER implementation initialized ResNet50 with ImageNet weights.
    model = AdaptiveResNet50(7, pretrained=True).to(device)
    opt, loss_fn, best = torch.optim.Adam(model.parameters(), lr=lr), nn.CrossEntropyLoss(), float("inf")
    for _ in range(epochs):
        model.train()
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            loss_fn(model(x),y).backward(); opt.step()
        model.eval(); total=count=0
        with torch.inference_mode():
            for x,y in val_loader:
                x,y=x.to(device),y.to(device); total += float(loss_fn(model(x),y))*len(y); count += len(y)
        score=total/max(1,count)
        if score < best:
            best=score; save(model, output, stage="fer2013", val_loss=best)
    return best


def train_sports(directory, fer_checkpoint, output, epochs=20, batch_size=16,
                 lr=1e-5, device="cpu"):
    """Fine-tune the same ResNet50 on the three class subfolders.

    This retains the prototype's image-level split; it is not video-group safe.
    """
    from torchvision.datasets import ImageFolder
    from torchvision import transforms
    transform=transforms.Compose([
        transforms.Grayscale(num_output_channels=3), transforms.Resize((197,197)),
        transforms.ToTensor(), transforms.Normalize([128.8006/255.]*3,[64.6497/255.]*3)])
    data=ImageFolder(directory,transform=transform)
    if len(data.classes)!=3:
        raise ValueError("Sports data must contain exactly three class folders")
    nv=max(1,len(data)//5)
    train,val=random_split(data,[len(data)-nv,nv],generator=torch.Generator().manual_seed(42))
    train_loader=DataLoader(train,batch_size=batch_size,shuffle=True)
    val_loader=DataLoader(val,batch_size=batch_size)
    model=AdaptiveResNet50(7).to(device)
    state=torch.load(fer_checkpoint,map_location=device)
    model.load_state_dict(state.get("state_dict",state))
    model.classifier=nn.Linear(model.embedding_dim,3).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=lr); loss_fn=nn.CrossEntropyLoss(); best=float("inf")
    for _ in range(epochs):
        model.train()
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            loss_fn(model(x),y).backward(); opt.step()
        model.eval(); total=count=0
        with torch.inference_mode():
            for x,y in val_loader:
                x,y=x.to(device),y.to(device); total+=float(loss_fn(model(x),y))*len(y); count+=len(y)
        best=min(best,total/max(1,count))
        save(model,output,stage="sports",classes=data.classes,val_loss=best)
    return best


def train_temporal(directory, output, epochs=20, batch_size=16, lr=1e-4,
                   length=30, beta=.1, device="cpu"):
    data=VideoWindows(directory,length)
    if not len(data):
        raise ValueError("No full sequence windows available")
    loader=DataLoader(data,batch_size=batch_size,shuffle=True)
    model=TemporalLSTM().to(device); opt=torch.optim.Adam(model.parameters(),lr=lr)
    for epoch in range(epochs):
        model.train(); sums=[0.,0.,0.]; count=0
        for x in loader:
            x=x.to(device); opt.zero_grad(set_to_none=True)
            z=model(x); total,smooth,preserve=model.loss(x,z,beta)
            total.backward(); opt.step()
            sums=[a+float(v.detach()) for a,v in zip(sums,(total,smooth,preserve))]; count+=1
        print("epoch",epoch+1,"losses",[v/max(1,count) for v in sums])
    save(model,output,stage="temporal",sequence_length=length)
    return model
