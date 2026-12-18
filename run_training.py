import argparse, json, random, time, subprocess, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
import hashlib

def audit(data):
    seen={}; counts={}
    for split in ['training','validation','testing']:
        imgs=data/split/'imgs'; masks=data/split/'masks'; files=sorted(imgs.glob('*.png')); counts[split]=len(files)
        if not files or {p.name for p in files}!={p.name for p in masks.glob('*.png')}: raise ValueError('Invalid split '+split)
        for p in files:
            x=np.asarray(Image.open(p).convert('RGB')); m=np.asarray(Image.open(masks/p.name))
            if m.shape!=x.shape[:2] or not np.isin(m,[0,1,2]).all(): raise ValueError('Invalid mask '+str(p))
            h=hashlib.sha256(str(x.shape).encode()+x.tobytes()).hexdigest()
            if h in seen and seen[h][0]!=split: raise ValueError(f'Cross-split duplicate {seen[h]} vs {split}/{p.name}')
            seen[h]=(split,p.name)
    return counts

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--data-root',default='data_focus'); p.add_argument('--output',required=True); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    c=json.loads(Path(a.config).read_text()); t=c.get('training',{}); kind=t.get('kind'); data=Path(a.data_root).resolve(); out=Path(a.output).resolve()
    if kind not in ['unet','nnunet','external']: raise SystemExit('Training unavailable: '+c.get('blocker','configure training first'))
    counts=audit(data); out.mkdir(parents=True,exist_ok=False); start=time.time(); meta=dict(config=c,counts=counts,seed=a.seed,status='running',patient_independence='not verified'); path=out/'training_metadata.json'; path.write_text(json.dumps(meta,indent=2))
    try:
        random.seed(a.seed); np.random.seed(a.seed)
        if kind=='unet':
            import torch
            from benchmark import unet_train as u
            torch.manual_seed(a.seed); u.DATA_DIR=data; u.CHECKPOINT_DIR=out
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=u.UNet(n_channels=3,n_classes=3,bilinear=False).to(device)
            u.train_model(model,device,t.get('epochs',50),t.get('batch_size',1),t.get('learning_rate',.0001),c.get('scale',.5),t.get('amp',True))
            if not (out/'best_model.pth').exists(): raise RuntimeError('No best checkpoint')
        elif kind=='nnunet':
            from benchmark.nnunet import train
            train(c,data); meta['seed_note']='native nnU-Net controls its own random state'
        else:
            env=os.environ.copy(); env.update(BENCH_DATA_ROOT=str(data),BENCH_OUTPUT=str(out),BENCH_SEED=str(a.seed)); subprocess.run(t['command'],check=True,env=env,cwd=t.get('cwd','.'))
        meta['status']='completed'
    except BaseException:
        meta['status']='failed'; raise
    finally:
        meta['duration_seconds']=time.time()-start; path.write_text(json.dumps(meta,indent=2))
if __name__=='__main__': main()
