"""How often relaxed controllers concentrate under constant expected reward.

This is an exposure diagnostic, NOT a theorem about false-positive probability
or an optimization benchmark. All methods use identical rewards and directions.
"""
from pathlib import Path
import os,json,hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from study_relaxed_optimizer import ROOT,PRIMARY,factory
from robust_lambda_search import write_csv

c=json.loads((ROOT/'config.json').read_text())
for file,digest in c['source_sha256'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
rows=[];raw={};n=64;steps=128
for d in [12,80]:
    for B in [8,32]:
        for beta in [.9,.98]:
            for method in PRIMARY:
                rng=np.random.default_rng(np.random.SeedSequence([119661,d,B,int(beta*100)]))
                state,_=factory(np.zeros((n,d)),.1,1.,dict(pairs=B,prompts=4),method,beta)
                total=np.zeros(n);active=np.zeros(n);veto=np.zeros(n)
                for t in range(steps):
                    state.ask(rng.normal(size=(n,B,d)))
                    if t>=8:total+=state.lam;active+=(state.lam>1.1)
                    rp=(rng.random((n,B,4))<.5).astype(float);rm=(rng.random((n,B,4))<.5).astype(float)
                    state.tell(rp,rm)
                    if t>=8:veto+=state.metrics.get('veto',0.)
                assert state.rollouts==steps*2*B*4
                values=np.stack([total,active,veto])/(steps-8);key=f'd{d}_b{B}_beta{beta}_{method}';raw[key]=values
                rows.append(dict(dimension=d,directions=B,beta=beta,method=method,runs=n,steps=steps,
                    rollouts_per_run=state.rollouts,mean_lambda=float(values[0].mean()),active_fraction=float(values[1].mean()),
                    veto_fraction=float(values[2].mean())))
            print('NULL',d,B,beta,flush=True)
write_csv(ROOT/'null_summary.csv',rows)
np.savez_compressed(ROOT/'null_raw.npz',**raw)
(ROOT/'null_protocol.json').write_text(json.dumps(dict(seed=119661,replicates=n,steps=steps,
    p=.5,outcomes='Independent Bernoulli(0.5) at both signs; expected reward constant everywhere.',
    warning='Concentration under null is a diagnostic, not a certified false-discovery rate.',source_sha256=c['source_sha256']),indent=2))
print('NULL COMPLETE',len(rows)*n,'runs')
