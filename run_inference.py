import argparse, importlib, json, hashlib, platform, time, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch

def run(config, images, output, device, warmup, repeats):
    if warmup<0 or repeats<1: raise ValueError('Invalid timing counts')
    paths=sorted(Path(images).glob('*.png'))
    if not paths: raise ValueError('No input images')
    output=Path(output)
    if output.exists(): raise FileExistsError(f'{output} exists; choose a new run directory')
    output.parent.mkdir(parents=True,exist_ok=True)
    if 'adapter' not in config: raise ValueError(config.get('blocker','Adapter not configured'))
    module,cls=config['adapter'].split(':')
    adapter=getattr(importlib.import_module(module),cls)(config,device)
    def sync():
        if device.type=='cuda': torch.cuda.synchronize(device)
    tmp=Path(tempfile.mkdtemp(prefix='.inference-',dir=output.parent))
    try:
        (tmp/'predictions').mkdir(); rows=[]
        with torch.inference_mode():
            for path in paths:
                with Image.open(path) as im: size=im.size
                prepared=adapter.prepare(path)
                for _ in range(warmup): adapter.forward(prepared)
                sync(); forward=[]; end=[]
                if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
                for _ in range(repeats):
                    sync(); t=time.perf_counter(); adapter.forward(prepared); sync(); forward.append((time.perf_counter()-t)*1000)
                    sync(); t=time.perf_counter(); p=adapter.prepare(path); pred=np.asarray(adapter.finish(adapter.forward(p),p)); sync(); end.append((time.perf_counter()-t)*1000)
                if pred.shape!=(size[1],size[0]) or not np.issubdtype(pred.dtype,np.integer) or not np.isin(pred,[0,1,2]).all(): raise ValueError(f'Invalid prediction: {path.name}')
                Image.fromarray(pred.astype(np.uint8)).save(tmp/'predictions'/path.name)
                rows.append(dict(filename=path.name,forward_ms=np.mean(forward),end_to_end_ms=np.mean(end),peak_gpu_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None))
        timing=pd.DataFrame(rows)
        if adapter.metadata().get('forward_scope'): timing=timing.drop(columns=['forward_ms'])
        timing.to_csv(tmp/'timing.csv',index=False)
        meta=dict(adapter.metadata(),model=config['name'],device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,torch=str(torch.__version__),cuda=torch.version.cuda,python=platform.python_version(),warmup=warmup,repeats=repeats,training_data=config.get('training_data','unknown'),config=config,timing_scope='end-to-end includes decode, preprocessing, transfer, forward, postprocessing; excludes saving')
        if config.get('checkpoint') and Path(config['checkpoint']).is_file():
            cp=Path(config['checkpoint']); h=hashlib.sha256()
            with cp.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
            meta.update(checkpoint=str(cp),checkpoint_sha256=h.hexdigest(),checkpoint_bytes=cp.stat().st_size)
        (tmp/'metadata.json').write_text(json.dumps(meta,indent=2)); tmp.rename(output)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--images',default='data_focus/testing/imgs'); p.add_argument('--output',required=True); p.add_argument('--device',default='cuda'); p.add_argument('--warmup',type=int,default=5); p.add_argument('--repeats',type=int,default=10); a=p.parse_args()
    run(json.loads(Path(a.config).read_text()),a.images,a.output,torch.device(a.device),a.warmup,a.repeats)
if __name__=='__main__': main()
