import argparse
import csv
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from benchmark.hybrid_model import Hybrid

SIZE = 256

def tensor(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32).copy())[None] / 255

def strong(image):
    image = ImageEnhance.Brightness(image).enhance(random.uniform(.65, 1.35))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(.65, 1.35))
    if random.random() < .5:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(.1, 1.5)))
    return tensor(image)

class Labeled(Dataset):
    def __init__(self, root, train):
        self.root = root
        self.paths = sorted((root / 'imgs').glob('*.png'))
        self.train = train
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]
        image = Image.open(p).convert('L').resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        mask = Image.open(self.root / 'masks' / p.name)
        if self.train:
            mask = mask.resize((SIZE, SIZE), Image.Resampling.NEAREST)
            if random.random() < .5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return tensor(image), torch.from_numpy(np.array(mask, dtype=np.int64))

class Unlabeled(Dataset):
    def __init__(self, manifest):
        with open(manifest) as f:
            self.paths = [r['absolute_path'] for r in csv.DictReader(f)]
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert('L').resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        if random.random() < .5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return tensor(image), strong(image), strong(image)

def dice(logits, target, valid=None):
    p = logits.float().softmax(1)
    y = F.one_hot(target.long(), 3).permute(0,3,1,2).float()
    if valid is not None:
        p = p * valid[:, None]
        y = y * valid[:, None]
    dims = (0,2,3)
    return (1 - (2*(p*y).sum(dims)+1e-5)/(p.square().sum(dims)+y.square().sum(dims)+1e-5)).mean()

def supervised(model, x, y):
    pred, aux, edge = model(x, auxiliary=True)
    def seg(z):
        z = F.interpolate(z, size=y.shape[-2:], mode='bilinear', align_corners=False)
        return (F.cross_entropy(z.float(), y) + dice(z,y))/2
    loss = seg(pred)
    for weight, z in zip((.6,.4,.3,.2), aux):
        loss = loss + weight * seg(z)
    masks = F.one_hot(y,3).permute(0,3,1,2)[:,1:].float()
    dilated = F.max_pool2d(masks,3,1,1)
    eroded = 1-F.max_pool2d(1-masks,3,1,1)
    boundary = (dilated-eroded).amax(1,keepdim=True)
    edge = F.interpolate(edge,size=y.shape[-2:],mode='bilinear',align_corners=False)
    return loss + F.binary_cross_entropy_with_logits(edge.float(),boundary,pos_weight=edge.new_tensor(10.).float())


def cutmix(x, donor, target, dt, confidence, dc):
    x, target, confidence = x.clone(), target.clone(), confidence.clone()
    for i in range(len(x)):
        side = int(SIZE * random.uniform(.25,.65)**.5)
        a, b = random.randint(0,SIZE-side), random.randint(0,SIZE-side)
        sl = (slice(a,a+side),slice(b,b+side))
        x[i,:,sl[0],sl[1]] = donor[i,:,sl[0],sl[1]]
        target[i,sl[0],sl[1]] = dt[i,sl[0],sl[1]]
        confidence[i,sl[0],sl[1]] = dc[i,sl[0],sl[1]]
    return x,target,confidence

@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    scores = [[], []]
    for x,y in loader:
        y = y.to(device)
        pred = F.interpolate(model(x.to(device)), size=y.shape[-2:], mode='bilinear', align_corners=False).argmax(1)
        for c in (1,2):
            a,b = pred==c,y==c
            n = a.sum()+b.sum()
            if n: scores[c-1].append((2*(a&b).sum()/n).item())
    return float(np.mean([np.mean(s) for s in scores if s]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--ssl',action='store_true')
    p.add_argument('--threshold',type=float,default=.9)
    p.add_argument('--pretrained',default='checkpoints/pretrained/resnet50_imagenet.pth')
    p.add_argument('--manifest',default='configs/unimatch_unlabeled.csv')
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--freeze-bn',action='store_true')
    p.add_argument('--init-checkpoint')
    a=p.parse_args()
    seed=int(os.environ.get('BENCH_SEED',42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    root=Path(os.environ['BENCH_DATA_ROOT']); out=Path(os.environ['BENCH_OUTPUT'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if a.bf16 and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('BF16 unsupported')
    model=Hybrid(a.pretrained).to(device)
    if a.init_checkpoint:
        model.load_state_dict(torch.load(a.init_checkpoint,map_location="cpu",weights_only=True))
    def train_mode():
        model.train()
        if a.freeze_bn:
            for module in model.modules():
                if isinstance(module,nn.BatchNorm2d): module.eval()
    groups=[[],[]]
    for name,param in model.named_parameters():
        if param.requires_grad: groups[int(not name.startswith('encoder.'))].append(param)
    rates=[1e-4,1e-3]
    opt=torch.optim.AdamW([{'params':g,'lr':lr} for g,lr in zip(groups,rates)],weight_decay=.01)
    train=DataLoader(Labeled(root/'training',True),batch_size=a.batch_size,shuffle=True,drop_last=True)
    val=DataLoader(Labeled(root/'validation',False),batch_size=1)
    u=Unlabeled(a.manifest) if a.ssl else None
    best=-1
    for epoch in range(a.epochs):
        train_mode()
        sums=[]
        for step,(x,y) in enumerate(train):
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            def forward(z, fp=False):
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.bf16):
                    return model(z,need_fp=fp)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.bf16):
                loss=supervised(model,x,y)
            loss.backward()
            total=loss.item()
            if u is not None:
                def sample():
                    rows=[u[random.randrange(len(u))] for _ in range(len(x))]
                    return [torch.stack(v).to(device) for v in zip(*rows)]
                w,s1,s2=sample(); dw,ds1,ds2=sample()
                model.eval()
                with torch.no_grad():
                    dc,dt=forward(dw).float().softmax(1).max(1)
                train_mode()
                normal,fp=forward(w,True)
                conf,target=normal.detach().float().softmax(1).max(1)
                term=.5*dice(fp,target,conf>=a.threshold)
                term.backward(); total+=term.item()
                for s,ds in [(s1,ds1),(s2,ds2)]:
                    mixed,t,c=cutmix(s,ds,target,dt,conf,dc)
                    term=.25*dice(forward(mixed),t,c>=a.threshold)
                    term.backward(); total+=term.item()
                    term=.25*dice(forward(ds),dt,dc>=a.threshold)
                    term.backward(); total+=term.item()
            if not np.isfinite(total): raise RuntimeError('Nonfinite loss')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.,error_if_nonfinite=True)
            opt.step()
            progress=(epoch*len(train)+step+1)/(a.epochs*len(train))
            for g,lr in zip(opt.param_groups,rates): g['lr']=lr*(1-progress)**.9
            sums.append(total)
            if step%20==0: print(f'Epoch {epoch+1} step {step+1}/{len(train)} loss {total:.4f}',flush=True)
        score=validate(model,val,device)
        print(f'Epoch {epoch+1}: loss={np.mean(sums):.4f}, val Dice={score:.4f}',flush=True)
        with open(out/'training_log.csv','a') as f:
            if epoch==0: f.write('epoch,loss,val_dice\n')
            f.write(f'{epoch+1},{np.mean(sums)},{score}\n')
        if score>best:
            best=score
            torch.save(model.state_dict(),out/'best_model.pth')

if __name__=='__main__': main()
