"""Overall descriptive ranking: equal weight for each regime and fixed toy.

Resample the same seed clusters across ALL regimes, preserving correlations.
The result normalizes by each regime's baseline; it is not one common budget.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from study_relaxed_optimizer import ROOT
from robust_lambda_search import write_csv
c=json.loads((ROOT/'config.json').read_text());f=json.loads((ROOT/'frozen.json').read_text())
assert hashlib.sha256((ROOT/'settings.json').read_bytes()).hexdigest()==f['settings_sha256']
data={}
for m in c['primary']:
    values=[]
    for reg in c['regimes']:
        for case in c['cases']:
            with np.load(ROOT/'test'/f'{reg["id"]}__{case["id"]}__{m}.npz') as z:
                np.testing.assert_array_equal(z['seeds'],c['test_seeds']);values.append(z['losses'][-1,0])
    data[m]=np.log(np.clip(np.stack(values),1e-12,1e12))
indices=np.random.default_rng(119517).integers(len(c['test_seeds']),size=(20000,len(c['test_seeds'])))
rows=[]
for m in c['primary']:
    for ref in ['iso','cos4']:
        delta=(data[m]-data[ref]).mean(axis=0);boot=delta[indices].mean(axis=1);lo,hi=np.exp(np.quantile(boot,[.025,.975]))
        rows.append(dict(method=m,reference=ref,ratio=float(np.exp(delta.mean())),ci_low=float(lo),ci_high=float(hi),
            regimes=3,cases=8,seed_clusters=64,nominee=m==f['nominee']))
ranked=sorted([r for r in rows if r['reference']=='iso'],key=lambda r:r['ratio'])
ranked=[dict(rank=i+1,**r) for i,r in enumerate(ranked)]
write_csv(ROOT/'overall_ranking.csv',ranked);write_csv(ROOT/'overall_comparisons.csv',rows)
for r in ranked:print(r)
print('NOMINEE_VS_COS',next(r for r in rows if r['method']==f['nominee'] and r['reference']=='cos4'))
