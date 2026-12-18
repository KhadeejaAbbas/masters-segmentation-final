import argparse,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',required=True); p.add_argument('--output',required=True); p.add_argument('--data-root',default='data_focus'); p.add_argument('--manifest'); p.add_argument('--visual-cases'); a=p.parse_args()
if Path(a.output).exists(): raise SystemExit('Choose new comparison output')
root=Path(a.data_root)
cmd=[sys.executable,'evaluate.py','--runs',*a.runs,'--output',a.output,'--data-root',str(root),'--images',str(root/'testing/imgs'),'--masks',str(root/'testing/masks')]
for k in ['manifest','visual_cases']:
    if getattr(a,k): cmd.extend(['--'+k.replace('_','-'),getattr(a,k)])
subprocess.run(cmd,check=True)
subprocess.run([sys.executable,'select_visual_cases.py','--input',str(Path(a.output)/'per_image_metrics.csv')],check=True)
