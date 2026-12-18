"""Native PNG dataset conversion with explicit fixed validation split."""
import os, json, shutil, subprocess
from pathlib import Path
from PIL import Image
import numpy as np

def environment(c):
    root=Path(c['workspace']).resolve(); env=os.environ.copy()
    for k,v in [('nnUNet_raw','raw'),('nnUNet_preprocessed','preprocessed'),('nnUNet_results','results')]:
        p=root/v; p.mkdir(parents=True,exist_ok=True); env[k]=str(p)
    return env

def train(c, data):
    env=environment(c); name=c['dataset']; raw=Path(env['nnUNet_raw'])/name
    raw.mkdir(exist_ok=False)
    for sub in ['imagesTr','labelsTr']: (raw/sub).mkdir()
    split={'train':[], 'val':[]}
    for source,key in [('training','train'),('validation','val')]:
        for p in sorted((data/source/'imgs').glob('*.png')):
            case=source+'_'+p.stem; split[key].append(case)
            Image.open(p).convert('RGB').save(raw/'imagesTr'/f'{case}_0000.png')
            mask=np.asarray(Image.open(data/source/'masks'/p.name))
            Image.fromarray(mask.astype('uint8')).save(raw/'labelsTr'/f'{case}.png')
    (raw/'dataset.json').write_text(json.dumps(dict(channel_names={'0':'RGB'},labels={'background':0,'cardiac':1,'thorax':2},numTraining=sum(map(len,split.values())),file_ending='.png',overwrite_image_reader_writer='NaturalImage2DIO'),indent=2))
    # Store RGB as three independent grayscale modality files.
    d=json.loads((raw/'dataset.json').read_text()); d['channel_names']={'0':'R','1':'G','2':'B'}; (raw/'dataset.json').write_text(json.dumps(d))
    for p in list((raw/'imagesTr').glob('*_0000.png')):
        rgb=Image.open(p).convert('RGB'); stem=p.name[:-9]
        for i,ch in enumerate(rgb.split()): ch.save(raw/'imagesTr'/f'{stem}_{i:04d}.png')
    subprocess.run(['nnUNetv2_plan_and_preprocess','-d',str(c['dataset_id']),'--verify_dataset_integrity'],env=env,check=True)
    dest=Path(env['nnUNet_preprocessed'])/name/'splits_final.json'; dest.write_text(json.dumps([split],indent=2))
    subprocess.run(['nnUNetv2_train',str(c['dataset_id']),'2d','0','-tr',c.get('trainer','nnUNetTrainer')],env=env,check=True)
