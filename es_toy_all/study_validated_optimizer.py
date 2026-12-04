"""Actual optimization benchmark of the proposed alignment-validated controller.

Four primary methods get the same beta/LR/sigma search and fresh test seeds.
The 128-step 256-rollout calibration uses a prefix of the 512-step trajectory;
its setting selection reads ONLY that prefix. No optimizer uses the horizon.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
from datetime import datetime,timezone
from collections import deque
import argparse,json,time,hashlib
import numpy as np
from batch_ellipsoid_es import BatchEllipsoidES,DEFAULTS
from alignment_validated_es import ValidatedEllipsoidES
from rl_reward_toys import RewardToy
from study_batch_ellipsoid import cases,true_gradient
from robust_lambda_search import measure,write_csv
from study_eight_rollouts import choose

ROOT=Path('batch_ellipsoid_results/validated_optimizer')
PRIMARY=['iso','cos4','fresh4','validated4']
ABLATIONS=['iso_matched','cos_matched','validated1','validated10','validated_reset','validated1_reset','blocks','score4']
SOURCE_FILES=['study_validated_optimizer.py','alignment_validated_es.py','batch_ellipsoid_es.py','rl_reward_toys.py','study_batch_ellipsoid.py','robust_lambda_search.py','study_eight_rollouts.py','es_experiment.py']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class BlockES(BatchEllipsoidES):
    """Existing nonoverlap-block diagnostic, with unchanged optimization cost."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.blocks=deque(maxlen=20);self.block_lambda=self.lam.copy()
    def ask(self,z):
        super().ask(z)
        if len(self.blocks)==20:
            b=np.stack(self.blocks);g0=b[:10].sum(axis=0);g1=b[10:].sum(axis=0)
            cos=np.sum(g0*g1,axis=-1)/np.maximum(np.linalg.norm(g0,axis=-1)*np.linalg.norm(g1,axis=-1),1e-30)
            target=1+3*np.maximum(np.clip(cos,-1,1),0)**2
            if self.t>=self.c['warmup'] and (self.t-self.c['warmup'])%self.c['refresh']==0:
                self.block_lambda=np.where(target>self.block_lambda,np.sqrt(self.block_lambda*target),target)
        self.lam=self.block_lambda.copy();self.a=self.d/(self.d-1+self.lam)
        proj=np.sum(z*self.axis[...,None,:],axis=-1)
        self.eps=np.sqrt(self.a)[...,None,None]*(z+(np.sqrt(self.lam)-1)[...,None,None]*proj[...,None]*self.axis[...,None,:])
        return self.x[...,None,:]+self.sigma[...,None,None]*self.eps,self.x[...,None,:]-self.sigma[...,None,None]*self.eps
    def tell(self,*rewards):
        old=self.cm.copy();super().tell(*rewards);self.blocks.append((self.cm-self.c['beta']*old)/(1-self.c['beta']))

def factory(x,rates,sigmas,regime,method,beta):
    opts=dict(DEFAULTS,pairs=regime['pairs'],prompts=regime['prompts'],beta=beta,lambda_max=4.)
    if method.startswith('validated'):
        opts.update(margin=.5,shape_interval=1 if method.startswith('validated1') and method!='validated10' else 10 if method=='validated10' else 4,
                    reset_opposed='reset' in method,sign_margin=2.)
        state=ValidatedEllipsoidES(x,rates,sigmas,**opts)
    else:
        opts['shape']='isotropic' if method in ['iso','iso_matched'] else 'fresh' if method=='fresh4' else 'score' if method=='score4' else 'cosine'
        state=(BlockES if method=='blocks' else BatchEllipsoidES)(x,rates,sigmas,**opts)
    return state,opts

def run(toy,seeds,rates,sigmas,regime,method,beta,diagnostics=False):
    D=regime['pairs'];N=regime['prompts'];steps=regime['budget']//(2*D*N)
    shape=(len(rates),len(seeds));x=np.broadcast_to(toy.initial(seeds),shape+(toy.d,)).copy()
    state,opts=factory(x,np.asarray(rates)[:,None],np.asarray(sigmas)[:,None],regime,method,beta)
    streams=[[np.random.default_rng(np.random.SeedSequence([s,k])) for s in seeds] for k in [131,147,159]]
    directions,prompts,outcomes=streams
    losses=np.empty((steps+1,)+shape);losses[0]=toy.gap(x);alive=np.ones(shape,dtype=bool)
    keys=['lambda','active','isotropic','zero','true_alignment','q_safe','quality','reset','drop_to_isotropic','decision_accept']
    stats={k:np.zeros(shape) for k in keys};trace={k:[] for k in keys};trace['rollouts']=[]
    count=0;previous_lambda=np.ones(shape);stride=max(1,steps//256)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        for t in range(steps):
            z=np.stack([r.normal(size=(D,toy.d)) for r in directions])
            plus,minus=state.ask(np.broadcast_to(z[None],shape+(D,toy.d)))
            ty=np.stack([r.integers(toy.types,size=(D,N)) for r in prompts])
            u=np.stack([r.random((D,N) if toy.kind=='greedy' else (2,D,N)) for r in outcomes])
            rewards=[]
            for sign,points in enumerate([plus,minus]):
                prob=np.take_along_axis(toy.probabilities(points),ty[None],axis=-1)
                uniform=u if toy.kind=='greedy' else u[:,sign]
                rewards.append((uniform[None]<prob).astype(float))
            lam=state.lam.copy();zero=np.mean(rewards[0].mean(axis=-1)==rewards[1].mean(axis=-1),axis=-1)
            q=np.zeros(shape)
            if diagnostics:
                g=true_gradient(toy,state.x);q=(np.sum(g*state.axis,axis=-1)/np.maximum(np.linalg.norm(g,axis=-1),1e-30))**2
            metric=dict(lambda_=lam,active=(lam>1.1).astype(float),isotropic=(lam<=1.01).astype(float),zero=zero,true_alignment=q,
                        drop_to_isotropic=((previous_lambda>1.1)&(lam<=1.01)).astype(float))
            previous_lambda=lam;metric['lambda']=metric.pop('lambda_')
            state.tell(*rewards)
            metric.update(q_safe=state.evidence['q_lower'] if isinstance(state,ValidatedEllipsoidES) else np.zeros(shape),
                quality=state.evidence['quality'] if isinstance(state,ValidatedEllipsoidES) else np.zeros(shape),
                reset=np.asarray(state.metrics.get('momentum_reset',np.zeros(shape)),float),
                decision_accept=(state.evidence['quality']>0).astype(float) if isinstance(state,ValidatedEllipsoidES) else np.zeros(shape))
            value=toy.gap(state.x);alive&=np.isfinite(value)&np.isfinite(state.x).all(axis=-1)&(np.linalg.norm(state.x,axis=-1)<1e6)
            losses[t+1]=np.where(alive,value,np.inf)
            if t>=8:
                for key in keys:stats[key]+=np.where(alive,metric[key],0)
                count+=1
            if diagnostics and (t%stride==0 or t==steps-1):
                for key in keys:trace[key].append(metric[key].copy())
                trace['rollouts'].append(np.full(shape,t*2*D*N))
            for key in ['x','m','cm']:setattr(state,key,np.where(alive[...,None],getattr(state,key),0.))
    assert state.rollouts==regime['budget']
    return losses,{k:v/max(count,1) for k,v in stats.items()},({k:np.stack(v) for k,v in trace.items()} if diagnostics else {}),opts

def config():
    return dict(regimes=[dict(id='b64',pairs=8,prompts=4,budget=32768,calibration_source='b64'),
        dict(id='b256',pairs=32,prompts=4,budget=32768,calibration_source='b256_long'),
        dict(id='b256_long',pairs=32,prompts=4,budget=131072,calibration_source='b256_long')],
        cases=cases(),primary=PRIMARY,ablations=ABLATIONS,betas=[0.,.9,.98],lr_grid=[float(2.**i) for i in range(-7,7)],sigma_grid=[.03,.1,.3,1.,3.],
        cal_seeds=list(range(101000,101004)),test_seeds=list(range(103000,103064)),
        source_sha256={f:sha(f) for f in SOURCE_FILES},
        policy='All primary methods tune the SAME 3 beta x 14 LR x 5 sigma grid on four NEW calibration seeds. New control margin=.5, k=4, cap=4, reset off are fixed, not optimized on task outcomes. Tests use 64 NEW seeds.',
        prefix_reuse='b256 calibration uses ONLY the first 128 updates of the b256_long calibration curves. Optimizer decisions do not depend on horizon. Each test regime uses its own selected settings and exactly its own budget.',
        fairness='Within every regime all methods have identical directions, prompts, steps and total scalar reward evaluations. Analysis gradients are never passed to optimizers.',
        ablation_policy='Ablations use validated4 beta/LR/sigma without retuning, with the same held-out seeds. They are causal sensitivity checks, not equally tuned competitors. No best-of-ablation performance claim.')

def save_run(path,c,case,regime,method,beta,seeds,rates,sigmas,resume,diagnostics=False):
    meta=dict(case=case,regime=regime,method=method,beta=beta,seeds=seeds,rates=list(rates),sigmas=list(sigmas))
    encoded=json.dumps(meta,sort_keys=True)
    if resume and path.exists():
        with np.load(path) as z:
            assert str(z['metadata'])==encoded,path
            return z['losses'],{k[5:]:z[k] for k in z.files if k.startswith('stat_')}
    loss,stats,tr,opts=run(RewardToy(**case['kwargs']),seeds,rates,sigmas,regime,method,beta,diagnostics)
    np.savez_compressed(path,losses=loss,seeds=seeds,rates=rates,sigmas=sigmas,metadata=encoded,options=json.dumps(opts),
        rollouts=regime['budget'],**{'stat_'+k:v for k,v in stats.items()},**{'trace_'+k:v.astype(np.float32) for k,v in tr.items()})
    return loss,stats

def calibrate(c,regime,resume):
    begin=time.perf_counter();rows=[];settings={}
    horizons=[r for r in c['regimes'] if r['calibration_source']==regime['id']]
    for case in c['cases']:
        grid=np.asarray(c['lr_grid'])*(.125 if case['kwargs'].get('geometry')=='valley' else 1.)
        rates=np.tile(grid,len(c['sigma_grid']));sigmas=np.repeat(c['sigma_grid'],len(grid))
        for method in PRIMARY:
            candidates={r['id']:[] for r in horizons}
            for beta in c['betas']:
                key='__'.join([regime['id'],case['id'],method,f'beta{beta}'])
                path=ROOT/'calibration'/f'{key}.npz'
                loss,_=save_run(path,c,case,regime,method,beta,c['cal_seeds'],rates,sigmas,resume)
                for r in horizons:
                    steps=r['budget']//(2*r['pairs']*r['prompts'])
                    for col,(eta,sigma) in enumerate(zip(rates,sigmas)):
                        candidates[r['id']].append(dict(regime=r['id'],case=case['id'],method=method,beta=beta,lr=float(eta),sigma=float(sigma),
                            source=path.relative_to(ROOT).as_posix(),column=col,prefix_steps=steps,
                            **measure(loss[:steps+1,col],r['pairs']*r['prompts'])))
            for r in horizons:
                best=choose(candidates[r['id']]);key='__'.join([r['id'],case['id'],method]);settings[key]={k:best[k] for k in ['beta','lr','sigma']}
                rows.extend(dict(row,selected=row is best) for row in candidates[r['id']])
            print('CAL',regime['id'],case['id'],method,'seconds',round(time.perf_counter()-begin,1),flush=True)
        write_csv(ROOT/f'calibration_{regime["id"]}.csv',rows)
        (ROOT/f'settings_{regime["id"]}.json').write_text(json.dumps(settings,indent=2))
    path=ROOT/f'settings_{regime["id"]}.json'
    (ROOT/f'frozen_{regime["id"]}.json').write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),settings_sha256=sha(path),source_sha256=c['source_sha256']),indent=2))
    (ROOT/f'runtime_calibration_{regime["id"]}.json').write_text(json.dumps(dict(seconds=time.perf_counter()-begin)))

def test(c,regime,resume,ablations=False):
    begin=time.perf_counter();rows=[];source=regime['calibration_source'];sp=ROOT/f'settings_{source}.json'
    frozen=json.loads((ROOT/f'frozen_{source}.json').read_text());assert sha(sp)==frozen['settings_sha256']
    settings=json.loads(sp.read_text());folder='ablations' if ablations else 'test';methods=ABLATIONS if ablations else PRIMARY
    for case in c['cases']:
        for method in methods:
            key='__'.join([regime['id'],case['id'],method]);selected='validated4' if ablations else method
            st=settings['__'.join([regime['id'],case['id'],selected])]
            loss,stats=save_run(ROOT/folder/f'{key}.npz',c,case,regime,method,st['beta'],c['test_seeds'],[st['lr']],[st['sigma']],resume,True)
            rows.append(dict(regime=regime['id'],case=case['id'],method=method,**st,**measure(loss[:,0],regime['pairs']*regime['prompts']),
                **{'mean_'+k:float(v.mean()) for k,v in stats.items()}))
        write_csv(ROOT/f'{folder}_{regime["id"]}.csv',rows)
        print(folder.upper(),regime['id'],case['id'],'seconds',round(time.perf_counter()-begin,1),flush=True)
    (ROOT/f'runtime_{folder}_{regime["id"]}.json').write_text(json.dumps(dict(seconds=time.perf_counter()-begin)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['init','calibration','test','ablations'],required=True)
    ap.add_argument('--regime',choices=['b64','b256','b256_long']);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    c=config();ROOT.mkdir(parents=True,exist_ok=True)
    for p in ['calibration','test','ablations']:(ROOT/p).mkdir(exist_ok=True)
    cp=ROOT/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==c,'Source/configuration changed after initialization'
    else:cp.write_text(json.dumps(c,indent=2))
    if a.phase=='init':print(json.dumps({k:c[k] for k in ['regimes','primary','cal_seeds','test_seeds','policy']},indent=2));return
    assert a.regime is not None
    regime=next(r for r in c['regimes'] if r['id']==a.regime)
    if a.phase=='calibration':
        assert a.regime==regime['calibration_source'],'Short 256 calibration is a prefix of long calibration'
        calibrate(c,regime,a.resume)
    else:test(c,regime,a.resume,a.phase=='ablations')
if __name__=='__main__':main()
