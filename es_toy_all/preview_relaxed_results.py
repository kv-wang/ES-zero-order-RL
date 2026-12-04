"""Read complete test regimes without changing configurations or selections."""
import argparse,json
import numpy as np
from study_relaxed_optimizer import ROOT,read
p=argparse.ArgumentParser();p.add_argument('--regime',required=True);a=p.parse_args()
c=json.loads((ROOT/'config.json').read_text());rows=read(ROOT/f'test_{a.regime}.csv')
assert len(rows)==len(c['primary'])*len(c['cases'])
curves={}
for q in c['cases']:
    for m in c['primary']:
        with np.load(ROOT/'test'/f'{a.regime}__{q["id"]}__{m}.npz') as z:curves[q['id'],m]=z['losses'][-1,0]
for m in c['primary']:
    metrics={}
    for group,cs in [('all',c['cases']),('sampled',[q for q in c['cases'] if q['kwargs'].get('kind')=='sampled'])]:
        delta=np.stack([np.log(np.clip(curves[q['id'],m],1e-12,1e12))-np.log(np.clip(curves[q['id'],'iso'],1e-12,1e12)) for q in cs])
        metrics[group]=float(np.exp(delta.mean()))
    rs=[r for r in rows if r['method']==m]
    print(dict(regime=a.regime,method=m,**metrics,mean_lambda=float(np.mean([float(r['mean_lambda']) for r in rs])),
        isotropic_fraction=float(np.mean([float(r['mean_isotropic']) for r in rs]))))
