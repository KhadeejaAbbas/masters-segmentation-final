import argparse, json, hashlib, platform
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon, friedmanchisquare
from itertools import combinations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES={1:'cardiac',2:'thorax'}
METRICS=['dice','iou','precision','recall','hd95','assd','relative_area_error','signed_area_bias']
def read_mask(path):
    x=np.asarray(Image.open(path))
    if x.ndim!=2 or not np.isin(x,[0,1,2]).all(): raise ValueError(f'Invalid label mask: {path}')
    return x

def metrics(p,g,spacing=(1,1)):
    p=np.asarray(p,bool); g=np.asarray(g,bool)
    if p.shape!=g.shape: raise ValueError('Mask shape mismatch')
    tp=int((p&g).sum()); fp=int((p&~g).sum()); fn=int((~p&g).sum()); pa=tp+fp; ga=tp+fn
    r=dict(dice=2*tp/(pa+ga) if pa+ga else 1.,iou=tp/(tp+fp+fn) if pa+ga else 1.,precision=tp/pa if pa else np.nan,recall=tp/ga if ga else np.nan,hd95=np.nan,assd=np.nan,relative_area_error=100*abs(pa-ga)/ga if ga else np.nan,signed_area_bias=100*(pa-ga)/ga if ga else np.nan,missed=int(ga>0 and pa==0),spurious=int(pa>0 and ga==0),both_empty=int(pa==ga==0),gt_pixels=ga,pred_pixels=pa)
    if pa and ga:
        ps=p&~binary_erosion(p); gs=g&~binary_erosion(g)
        d1=distance_transform_edt(~gs,sampling=spacing)[ps]; d2=distance_transform_edt(~ps,sampling=spacing)[gs]
        r.update(hd95=max(np.percentile(d1,95),np.percentile(d2,95)),assd=np.concatenate([d1,d2]).mean())
    return r

def summary(df,unit):
    rows=[]; rng=np.random.default_rng(42)
    for (model,cls),d in df.groupby(['model','class']):
        for m in METRICS:
            x=d[m].dropna().to_numpy(); u=d.groupby(unit)[m].mean().dropna().to_numpy(); ci=[np.nan,np.nan]
            if len(u)>1: ci=np.percentile(rng.choice(u,(2000,len(u)),replace=True).mean(1),[2.5,97.5])
            rows.append(dict(model=model,**{'class':cls},metric=m,n_valid=len(x),n_total=len(d),mean=x.mean() if len(x) else np.nan,sd=x.std(ddof=1) if len(x)>1 else np.nan,median=np.median(x) if len(x) else np.nan,q1=np.percentile(x,25) if len(x) else np.nan,q3=np.percentile(x,75) if len(x) else np.nan,unit_mean=u.mean() if len(u) else np.nan,ci_low=ci[0],ci_high=ci[1],n_units=len(u)))
    return pd.DataFrame(rows)

def temporal(df,manifest,preds,gt):
    rows=[]
    for clip,d in manifest.groupby('clip_id'):
        d=d.sort_values('frame_index'); items=list(d.itertuples())
        for a,b in zip(items,items[1:]):
            if b.frame_index-a.frame_index!=1: continue
            g1,g2=[read_mask(gt/x.filename) for x in (a,b)]
            if g1.shape!=g2.shape: continue
            for model,folder in preds.items():
                p1,p2=[read_mask(folder/x.filename) for x in (a,b)]
                for k,c in CLASSES.items():
                    p,q,r,s=[x==k for x in (p1,p2,g1,g2)]
                    def dice(x,y): return 2*(x&y).sum()/(x.sum()+y.sum()) if x.any() or y.any() else 1.
                    def displacement(x,y): return np.argwhere(y).mean(0)-np.argwhere(x).mean(0) if x.any() and y.any() else np.full(2,np.nan)
                    rows.append(dict(model=model,**{'class':c},clip_id=clip,frame_a=a.filename,frame_b=b.filename,pred_adjacent_dice=dice(p,q),gt_adjacent_dice=dice(r,s),adjacent_dice_error=abs(dice(p,q)-dice(r,s)),area_change_error_px=abs((int(q.sum())-int(p.sum()))-(int(s.sum())-int(r.sum()))),centroid_motion_error_px=np.linalg.norm(displacement(p,q)-displacement(r,s))))
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',required=True,help='NAME=run directory containing predictions/'); p.add_argument('--images',default='data_focus/testing/imgs'); p.add_argument('--masks',default='data_focus/testing/masks'); p.add_argument('--output',default='comparison_v2'); p.add_argument('--manifest'); p.add_argument('--visual-cases'); p.add_argument('--data-root',default='data_focus'); a=p.parse_args()
    images,gt,out=map(Path,[a.images,a.masks,a.output]); out.mkdir(parents=True,exist_ok=True)
    names=sorted(x.name for x in images.glob('*.png')); expected=set(names)
    if not names or expected!={x.name for x in gt.glob('*.png')}: raise ValueError('Image/mask filename mismatch or empty dataset')
    runs={}; preds={}; rows=[]; efficiency=[]
    for spec in a.runs:
        name,path=spec.split('=',1)
        if name in runs: raise ValueError('Duplicate model name')
        runs[name]=Path(path); preds[name]=Path(path)/'predictions'
        if expected!={x.name for x in preds[name].glob('*.png')}: raise ValueError(f'{name}: prediction filenames differ from test set')
    manifest=pd.read_csv(a.manifest,dtype={'filename':str,'patient_id':str,'clip_id':str}) if a.manifest else pd.DataFrame({'filename':names})
    if manifest.filename.duplicated().any() or set(manifest.filename)!=expected: raise ValueError('Manifest must contain each test image exactly once')
    unit='patient_id' if 'patient_id' in manifest else ('clip_id' if 'clip_id' in manifest else 'filename')
    if manifest[unit].isna().any(): raise ValueError('Missing evaluation unit ID')
    spacing_cols={'row_spacing_mm','col_spacing_mm'}; physical=spacing_cols<=set(manifest)
    if spacing_cols&set(manifest) and not physical: raise ValueError('Both spacing columns required')
    if physical and (not np.isfinite(manifest[list(spacing_cols)].to_numpy()).all() or (manifest[list(spacing_cols)]<=0).any().any()): raise ValueError('Invalid spacing')
    lookup=manifest.set_index('filename')
    # Exact decoded-image duplicate detection across splits; not patient-level verification.
    def digest(path):
        x=np.asarray(Image.open(path).convert('RGB')); return hashlib.sha256(str(x.shape).encode()+x.tobytes()).hexdigest()
    test_hash={digest(images/n):n for n in names}; overlaps=[]; checked=[]
    for split in ['training','validation']:
        folder=Path(a.data_root)/split/'imgs'; files=list(folder.glob('*.png')); checked.append(dict(split=split,count=len(files)))
        for f in files:
            h=digest(f)
            if h in test_hash: overlaps.append(dict(split=split,source=f.name,test=test_hash[h]))
    (out/'leakage_check.json').write_text(json.dumps(dict(checked=checked,exact_duplicates=overlaps,limitation='No patient-level training IDs or pretrained dataset provenance verified'),indent=2))
    if overlaps: raise ValueError('Exact train/validation vs test duplicate found; see leakage_check.json')
    for model,folder in preds.items():
        for n in names:
            g=read_mask(gt/n); pred=read_mask(folder/n)
            if g.shape!=pred.shape or Image.open(images/n).size!=(g.shape[1],g.shape[0]): raise ValueError(f'Shape mismatch: {model}/{n}')
            sp=tuple(lookup.loc[n,['row_spacing_mm','col_spacing_mm']]) if physical else (1,1)
            for k,c in CLASSES.items(): rows.append(dict(model=model,filename=n,**{'class':c},**metrics(pred==k,g==k,sp)))
        meta=runs[model]/'metadata.json'; timing=runs[model]/'timing.csv'; e=dict(model=model)
        if meta.exists(): e.update({k:v for k,v in json.loads(meta.read_text()).items() if k!='model'})
        if timing.exists():
            t=pd.read_csv(timing)
            if t.filename.duplicated().any() or set(t.filename)!=expected: raise ValueError('Timing filename mismatch')
            for col in ['forward_ms','end_to_end_ms','peak_gpu_mib']:
                if col in t: e[col+'_mean']=t[col].mean(); e[col+'_sd']=t[col].std(); e[col+'_max']=t[col].max()
            if e.get('end_to_end_ms_mean',0)>0: e['fps']=1000/e['end_to_end_ms_mean']
        efficiency.append(e)
    df=pd.DataFrame(rows).merge(manifest,on='filename',validate='many_to_one'); df.to_csv(out/'per_image_metrics.csv',index=False)
    summary(df,unit).to_csv(out/'summary.csv',index=False); df.groupby(['model','class'])[['missed','spurious','both_empty']].sum().to_csv(out/'failures.csv'); pd.DataFrame(efficiency).to_csv(out/'efficiency.csv',index=False)
    tests=[]
    for c,d in df.groupby('class'):
        w=d.groupby([unit,'model']).dice.mean().unstack().dropna()
        if len(w)<2: continue
        if len(w.columns)>=3:
            stat,pval=friedmanchisquare(*[w[x] for x in w]); tests.append(dict(class_name=c,test='Friedman',comparison='all',p=pval,n=len(w)))
        for x,y in combinations(w.columns,2):
            diff=w[x]-w[y]; pv=1. if np.all(diff==0) else wilcoxon(diff).pvalue
            tests.append(dict(class_name=c,test='Wilcoxon',comparison=f'{x} vs {y}',p=pv,n=len(w),mean_difference=diff.mean()))
    st=pd.DataFrame(tests)
    if len(st):
        st['holm_p']=np.nan; ix=st.index[(st.test=='Wilcoxon') & st.p.notna()]; ix=st.loc[ix].sort_values('p').index; st.loc[ix,'holm_p']=np.minimum(1,np.maximum.accumulate(st.loc[ix,'p'].to_numpy()*np.arange(len(ix),0,-1))) if len(ix) else []
    st.to_csv(out/'statistics.csv',index=False)
    if {'clip_id','frame_index'}<=set(manifest):
        if manifest[['clip_id','frame_index']].isna().any().any() or manifest.duplicated(['clip_id','frame_index']).any(): raise ValueError('Invalid clip/frame mapping')
        temporal(df,manifest,preds,gt).to_csv(out/'temporal.csv',index=False)
    for c,d in df.groupby('class'):
        fig, ax = plt.subplots()

        ax.boxplot(
            [d[d.model == m].dice for m in runs],
            tick_labels=list(runs)
        )

        ax.set(
            ylabel='Dice',
            title=c,
            ylim=(0, 1.05)
        )

        fig.tight_layout()
        fig.savefig(out / f'{c}_dice.png')
        plt.close(fig)
    if a.visual_cases:
        cases=json.loads(Path(a.visual_cases).read_text()); keys={'typical_successful','undersegmentation','oversegmentation','difficult_ambiguous'}
        if set(cases)!=keys or len(set(cases.values()))!=4 or not set(cases.values())<=expected: raise ValueError('Supply four distinct valid filenames in visual cases JSON')
        for case,n in cases.items():
            image=np.asarray(Image.open(images/n).convert('RGB')); g=read_mask(gt/n)
            fig,axes=plt.subplots(2,len(runs)+1,figsize=(4*(len(runs)+1),8),squeeze=False)
            for i,(model,folder) in enumerate([('Ground truth',None),*preds.items()]):
                pred=g if folder is None else read_mask(folder/n)
                for j,(k,c) in enumerate(CLASSES.items()):
                    ax=axes[j,i]; ax.imshow(image); mask=pred==k; truth=g==k
                    if truth.any() and not truth.all(): ax.contour(truth,levels=[.5],colors=['yellow'],linewidths=1)
                    if folder is not None:
                        rgba=np.zeros((*mask.shape,4)); rgba[mask&truth]=[0,1,0,.35]; rgba[mask&~truth]=[1,0,0,.55]; rgba[~mask&truth]=[0,.5,1,.55]; ax.imshow(rgba)
                    score=df[(df.model==model)&(df.filename==n)&(df['class']==c)]
                    ax.set_title(f'{model}: {c}'+(f'\nDice {score.dice.iloc[0]:.3f} | HD95 {score.hd95.iloc[0]:.2f}\nP {score.precision.iloc[0]:.3f} | R {score.recall.iloc[0]:.3f}' if len(score) else '')); ax.axis('off')
            fig.suptitle(f'{case}: {n} | yellow GT, green TP, red FP, blue FN'); fig.tight_layout(); fig.savefig(out/f'{case}.png',dpi=150); plt.close(fig)
    (out/'evaluation_metadata.json').write_text(json.dumps(dict(date=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),numpy=np.__version__,distance_units='mm' if physical else 'pixels',hd95='max of directional 95th percentiles',assd='pooled boundary pixel distances, not physical surface-length weighted',empty_policy='both empty Dice/IoU=1; undefined ratios and boundary distances NaN; failures separately counted',bootstrap='2000 resamples of unit means, seed 42',unit=unit,temporal='annotated adjacent frames only; no motion compensation',visual_cases=a.visual_cases,models=list(runs)),indent=2))
if __name__=='__main__': main()
