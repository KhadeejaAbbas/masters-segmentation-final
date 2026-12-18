import argparse, json, time, sys, hashlib, platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image
import torch
from unet import UNet

def load_checkpoint(path, device):
    # weights_only=True is safer on recent PyTorch; fall back for older versions.
    try:
        obj = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        state = obj["model_state_dict"]
    elif isinstance(obj, dict) and "state_dict" in obj:
        state = obj["state_dict"]
    else:
        state = obj
    # Support DataParallel checkpoints.
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state, obj


def load_image_and_mask(image_path, mask_path, scale):
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if image.size != mask.size:
        raise ValueError(f"Image/mask size mismatch for {image_path.name}: "
                         f"{image.size} vs {mask.size}")
    original_size = image.size  # (width, height)
    w, h = image.size
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    image_scaled = image.resize((nw, nh), Image.Resampling.BILINEAR)
    mask_scaled = mask.resize((nw, nh), Image.Resampling.NEAREST)
    image_array = np.asarray(image_scaled, dtype=np.float32) / 255.0
    image_array = image_array.transpose(2, 0, 1)
    mask_array = np.asarray(mask_scaled, dtype=np.uint8)
    if not np.isin(mask_array, [0, 1, 2]).all():
        raise ValueError(f"{mask_path} contains labels outside 0, 1, 2")
    # U-Net downsamples by 2^4. Pad bottom/right, then crop logits back.
    sh, sw = mask_array.shape
    ph, pw = (16 - sh % 16) % 16, (16 - sw % 16) % 16
    image_array = np.pad(image_array, ((0, 0), (0, ph), (0, pw)))
    tensor = torch.from_numpy(image_array.copy()).unsqueeze(0)
    return image, mask, tensor, (sh, sw), original_size


def model_parameter_count(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def infer_one(model, tensor, device, device_type, warmup=False):
    tensor = tensor.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return logits, elapsed_ms


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--images',default='data_focus/testing/imgs'); p.add_argument('--output',required=True); p.add_argument('--scale',type=float,default=.5); p.add_argument('--bilinear',action='store_true'); p.add_argument('--warmup',type=int,default=5); p.add_argument('--repeats',type=int,default=10); p.add_argument('--device',default='cuda'); p.add_argument('--training-data',default='FOCUS training split'); a=p.parse_args()
    assert 0<a.scale<=1 and a.repeats>0 and a.warmup>=0
    device=torch.device(a.device); model=UNet(n_channels=3,n_classes=3,bilinear=a.bilinear).to(device); state,_=load_checkpoint(a.checkpoint,device); model.load_state_dict(state); model.eval()
    out=Path(a.output); pred_dir=out/'predictions'; pred_dir.mkdir(parents=True,exist_ok=True)
    def sync():
        if device.type=='cuda': torch.cuda.synchronize(device)
    def prepare(path):
        with Image.open(path) as im: image=im.convert('RGB')
        w,h=image.size; sw,sh=max(1,int(w*a.scale)),max(1,int(h*a.scale)); x=np.asarray(image.resize((sw,sh),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)/255
        x=np.pad(x,((0,0),(0,(-sh)%16),(0,(-sw)%16)))
        return torch.from_numpy(x).unsqueeze(0).to(device),(sh,sw),(w,h)
    def finish(logits,shape,size):
        mask=logits[...,:shape[0],:shape[1]].argmax(1)[0].cpu().numpy().astype(np.uint8)
        return Image.fromarray(mask).resize(size,Image.Resampling.NEAREST)
    rows=[]
    with torch.inference_mode():
        for path in sorted(Path(a.images).glob('*.png')):
            x,shape,size=prepare(path)
            for _ in range(a.warmup): model(x)
            sync(); forward=[]; end=[]
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            for _ in range(a.repeats):
                sync(); t=time.perf_counter(); logits=model(x); sync(); forward.append((time.perf_counter()-t)*1000)
                sync(); t=time.perf_counter(); xx,ss,sz=prepare(path); pred=finish(model(xx),ss,sz); sync(); end.append((time.perf_counter()-t)*1000)
            pred.save(pred_dir/path.name)
            rows.append(dict(filename=path.name,forward_ms=np.mean(forward),end_to_end_ms=np.mean(end),peak_gpu_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,input_height=x.shape[-2],input_width=x.shape[-1]))
    if not rows: raise ValueError('No input images')
    pd.DataFrame(rows).to_csv(out/'timing.csv',index=False)
    total,trainable=model_parameter_count(model)
    meta=dict(model='UNet',checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),checkpoint_bytes=Path(a.checkpoint).stat().st_size,total_parameters=total,trainable_parameters=trainable,device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,torch=str(torch.__version__),cuda=torch.version.cuda,python=platform.python_version(),scale=a.scale,bilinear=a.bilinear,precision='float32',batch_size=1,warmup=a.warmup,repeats=a.repeats,training_data=a.training_data,timing_scope='end-to-end includes file decode, preprocessing, transfer, forward, postprocessing; excludes saving')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__': main()
