"""Prefetch independent calibration cells without changing seeds or settings.

Write to a temporary file, then atomically publish only if the main runner has
not already created the result. Duplicate computation adds no new information.
"""
from pathlib import Path
import os,argparse,hashlib,json,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from study_relaxed_optimizer import ROOT,save_run,NEW

p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--methods',nargs='+',choices=NEW,required=True);a=p.parse_args()
c=json.loads((ROOT/'config.json').read_text())
for file,digest in c['source_sha256'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
case=next(q for q in c['cases'] if q['id']==a.case);reg=next(r for r in c['regimes'] if r['id']=='b256_long')
grid=np.asarray(c['lr_grid'])*(.125 if case['kwargs'].get('geometry')=='valley' else 1.)
rates=np.tile(grid,len(c['sigma_grid']));sigmas=np.repeat(c['sigma_grid'],len(grid));temp=ROOT/'prefetch';temp.mkdir(exist_ok=True)
begin=time.perf_counter()
for m in a.methods:
    for beta in c['betas']:
        name=f'b256_long__{case["id"]}__{m}__beta{beta}.npz';dest=ROOT/'calibration'/name
        if dest.exists():continue
        pending=temp/name
        save_run(pending,case,reg,m,beta,c['cal_seeds'],rates,sigmas,False)
        if dest.exists():pending.unlink()
        else:pending.replace(dest)
    print('PREFETCH',a.case,m,'seconds',round(time.perf_counter()-begin,1),flush=True)
print('PREFETCH COMPLETE',flush=True)
