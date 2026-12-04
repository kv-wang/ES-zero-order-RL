"""Equal-total-rollout batch sweep, calibration first, independent tests second."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,time,hashlib
import numpy as np
from batch_ellipsoid_es import BatchEllipsoidES,DEFAULTS
from rl_reward_toys import RewardToy
from robust_lambda_search import measure,write_csv
from study_eight_rollouts import choose


def cases():
    return [dict(id='greedy_quad',kwargs={}),dict(id='greedy_ellipse',kwargs=dict(geometry='ellipsoid',dimension=20)),
            dict(id='greedy_valley',kwargs=dict(geometry='valley',dimension=8)),dict(id='greedy_sparse',kwargs=dict(initial_scale=3.)),
            dict(id='sampled_quad',kwargs=dict(kind='sampled')),dict(id='sampled_ellipse',kwargs=dict(kind='sampled',geometry='ellipsoid',dimension=20)),
            dict(id='greedy_high80',kwargs=dict(geometry='ellipsoid',dimension=80)),
            dict(id='sampled_high80',kwargs=dict(kind='sampled',geometry='ellipsoid',dimension=80))]


def variants():
    return [dict(id='iso',params=dict(shape='isotropic')),
            dict(id='cos4',params=dict(shape='cosine',lambda_max=4.)),
            dict(id='cos16',params=dict(shape='cosine',lambda_max=16.)),
            dict(id='fixed16',params=dict(shape='fixed',lambda_max=16.)),
            dict(id='fresh16',params=dict(shape='fresh',lambda_max=16.)),
            dict(id='score16',params=dict(shape='score',lambda_max=16.)),
            dict(id='score_corrected',params=dict(shape='score',lambda_max=16.,axis_source='corrected'))]


def true_gradient(toy,x):
    """Diagnostics ONLY. Never passed to ask/tell or any online decision."""
    p=toy.probabilities(x)
    if toy.geometry=='valley':
        residual=x[...,1:]-x[...,:-1]**2
        v=np.zeros_like(x);v[...,:-1]+=-400*x[...,:-1]*residual+2*(x[...,:-1]-1)
        v[...,1:]+=200*residual;v/=200*toy.d
        return v*np.mean(p*toy.scales,axis=-1)[...,None]
    y=x@toy.rotation
    return ((p@toy.weights/toy.types)*y)@toy.rotation.T


def run(toy,seeds,rates,sigmas,config,diagnostics=False):
    B=config['pairs'];P=config['prompts'];steps=config['budget']//(2*B*P)
    shape=(len(rates),len(seeds));x=np.broadcast_to(toy.initial(seeds),shape+(toy.d,)).copy()
    options={k:v for k,v in config.items() if k!='budget'}
    state=BatchEllipsoidES(x,np.array(rates)[:,None],np.array(sigmas)[:,None],**options)
    rngs=[[np.random.default_rng(np.random.SeedSequence([s,k])) for s in seeds] for k in [131,147,159]]
    directions,prompts,outcomes=rngs
    losses=np.empty((steps+1,)+shape,dtype=np.float64);losses[0]=toy.gap(x)
    alive=np.ones(shape,dtype=bool);sums={k:np.zeros(shape) for k in ['lam','sigma','alignment','reliability','zero','true_alignment','axis_cosine','nonzero_round']};count=0
    traces={k:[] for k in ['lam','sigma','alignment','reliability','zero','true_alignment','axis_cosine','rollouts']}
    stride=max(1,steps//256)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        for t in range(steps):
            z=np.stack([r.normal(size=(B,toy.d)) for r in directions])
            plus,minus=state.ask(np.broadcast_to(z[None],shape+(B,toy.d)))
            types=np.stack([r.integers(toy.types,size=(B,P)) for r in prompts])
            uniforms=np.stack([r.random((B,P) if toy.kind=='greedy' else (2,B,P)) for r in outcomes])
            rewards=[]
            for sign,points in enumerate([plus,minus]):
                ty=types.copy()
                if state.audit:ty[:,-1]=types[:,sign]
                p=np.take_along_axis(toy.probabilities(points),ty[None],axis=-1)
                u=uniforms.copy() if toy.kind=='greedy' else uniforms[:,sign].copy()
                if state.audit and toy.kind=='greedy':u[:,-1]=uniforms[:,sign]
                rewards.append((u[None]<p).astype(float))
            diff=rewards[0][...,:state.B,:].mean(axis=-1)-rewards[1][...,:state.B,:].mean(axis=-1)
            metric=dict(state.metrics,zero=np.mean(diff==0,axis=-1),nonzero_round=np.any(diff!=0,axis=-1).astype(float))
            if diagnostics:
                g=true_gradient(toy,state.x);gn=np.linalg.norm(g,axis=-1)
                cosine=np.sum(g*state.axis,axis=-1)/np.maximum(gn,1e-30)
                metric.update(true_alignment=cosine*cosine,axis_cosine=cosine)
            else:metric.update(true_alignment=np.zeros(shape),axis_cosine=np.zeros(shape))
            if t>=config['warmup']:
                for k in sums:sums[k]+=metric[k]
                count+=1
            if diagnostics and (t%stride==0 or t==steps-1):
                for k in traces:traces[k].append(np.full(shape,t*2*B*P) if k=='rollouts' else metric[k])
            state.tell(*rewards)
            value=toy.gap(state.x);alive&=np.isfinite(value)&np.isfinite(state.x).all(axis=-1)&(np.linalg.norm(state.x,axis=-1)<1e6)
            losses[t+1]=np.where(alive,value,np.inf)
            for key in ['x','m','cm']:setattr(state,key,np.where(alive[...,None],getattr(state,key),0.))
    assert state.rollouts==config['budget']
    stats={k:v/max(count,1) for k,v in sums.items()};stats.update(final_sigma=state.sigma,rollouts=np.full(shape,state.rollouts))
    return losses,stats,{k:np.stack(v) for k,v in traces.items()} if diagnostics else {}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['calibration','test'],required=True);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();root=Path('batch_ellipsoid_results');root.mkdir(exist_ok=True)
    for sub in ['calibration','test']:(root/sub).mkdir(exist_ok=True)
    config=dict(budget=32768,batches=[dict(id='b8',pairs=4,prompts=1),dict(id='b64',pairs=8,prompts=4),dict(id='b256',pairs=16,prompts=8)],
                cases=cases(),methods=variants(),cal_seeds=list(range(71000,71004)),test_seeds=list(range(73000,73016)),
                lr_grid=[float(2.**i) for i in range(-7,3)],sigma_grid=[.1,.3,1.],defaults=DEFAULTS,
                source_sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['batch_ellipsoid_es.py','rl_reward_toys.py']},
                budget_note='Same 32768 scalar answer rewards per run. All directions have independent prompt batches; signs share prompts. No full gradient drives controls.')
    path=root/'config.json'
    if path.exists():assert json.loads(path.read_text())==config,'Configuration changed: use a new experiment version'
    path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    start=time.perf_counter()
    def evaluate(path,case,batch,method,seeds,rates,sigmas,diagnostics=False):
        opts=dict(DEFAULTS,**{})
        opts.update(method['params']);opts.update(budget=config['budget'],pairs=batch['pairs'],prompts=batch['prompts'])
        meta=json.dumps(dict(case=case,options=opts,seeds=seeds,rates=list(rates),sigmas=list(sigmas)),sort_keys=True)
        if args.resume and path.exists():
            with np.load(path) as z:
                assert str(z['metadata'])==meta,path
                return z['losses'],{k[5:]:z[k] for k in z.files if k.startswith('stat_')}
        loss,stats,tr=run(RewardToy(**case['kwargs']),seeds,rates,sigmas,opts,diagnostics)
        # Store full float64 curves: report measures can be audited exactly.
        np.savez_compressed(path,losses=loss,rates=rates,sigmas=sigmas,seeds=seeds,metadata=meta,
                            **{'stat_'+k:v for k,v in stats.items()},**{'trace_'+k:v.astype(np.float32) for k,v in tr.items()})
        return loss,stats
    if args.phase=='calibration':
        rows=[];settings={}
        for batch in config['batches']:
            for case in config['cases']:
                pairs=batch['pairs']*batch['prompts'];grid=np.array(config['lr_grid'])*(.125 if case['kwargs'].get('geometry')=='valley' else 1.)
                rates=np.tile(grid,len(config['sigma_grid']));sigmas=np.repeat(config['sigma_grid'],len(grid))
                for method in config['methods']:
                    key='__'.join([batch['id'],case['id'],method['id']])
                    loss,_=evaluate(root/'calibration'/f'{key}.npz',case,batch,method,config['cal_seeds'],rates,sigmas)
                    rs=[dict(batch=batch['id'],case=case['id'],id=method['id'],lr=float(lr),sigma=float(si),**measure(loss[:,i],pairs)) for i,(lr,si) in enumerate(zip(rates,sigmas))]
                    best=choose(rs);settings[key]={k:best[k] for k in ['lr','sigma']};rows.extend(dict(r,selected=r is best) for r in rs)
                write_csv(root/'calibration_summary.csv',rows)
                (root/'selected_settings.json').write_text(json.dumps(settings,indent=2))
                print('CAL',batch['id'],case['id'],'seconds',round(time.perf_counter()-start,1),flush=True)
        ranking=[]
        for method in config['methods']:
            rs=[r for r in rows if r['id']==method['id'] and r['selected']]
            ranking.append(dict(id=method['id'],failures=sum(r['failures'] for r in rs),score=float(np.mean([r['score'] for r in rs]))))
        winner=min([r for r in ranking if r['id'] not in ['iso','fixed16']],key=lambda r:(r['failures'],r['score']))['id']
        (root/'adaptive_selection.json').write_text(json.dumps(dict(selected=winner,ranking=ranking,frozen_utc=datetime.now(timezone.utc).isoformat(),source='calibration only'),indent=2))
        print('CALIBRATION RANKING',ranking,'SELECTED',winner,flush=True)
    else:
        settings=json.loads((root/'selected_settings.json').read_text());rows=[]
        assert (root/'adaptive_selection.json').exists()
        for batch in config['batches']:
            for case in config['cases']:
                pairs=batch['pairs']*batch['prompts']
                for method in config['methods']:
                    key='__'.join([batch['id'],case['id'],method['id']]);st=settings[key]
                    loss,stats=evaluate(root/'test'/f'{key}.npz',case,batch,method,config['test_seeds'],[st['lr']],[st['sigma']],True)
                    rows.append(dict(batch=batch['id'],case=case['id'],id=method['id'],lr=st['lr'],sigma=st['sigma'],
                                     mean_lambda=float(stats['lam'].mean()),mean_true_alignment=float(stats['true_alignment'].mean()),
                                     mean_alignment_estimate=float(stats['alignment'].mean()),zero=float(stats['zero'].mean()),
                                     final_reward=1-float(np.median(loss[-1,0])),**measure(loss[:,0],pairs)))
                write_csv(root/'test_summary.csv',rows)
                print('TEST',batch['id'],case['id'],'seconds',round(time.perf_counter()-start,1),flush=True)
    (root/f'runtime_{args.phase}.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start)))


if __name__=='__main__':main()
