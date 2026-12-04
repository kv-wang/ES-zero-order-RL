"""Strict eight-rollout ES benchmark: one scalar reward per generated answer."""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,json,time
import numpy as np
from eight_rollout_es import EightRolloutES
from rl_reward_toys import RewardToy
from robust_lambda_search import measure,write_csv


def cases():
    return [dict(id='greedy_quad',kwargs=dict(),group='greedy'),
            dict(id='greedy_ellipse',kwargs=dict(geometry='ellipsoid',dimension=20),group='greedy'),
            dict(id='greedy_valley',kwargs=dict(geometry='valley',dimension=8),group='greedy'),
            dict(id='greedy_sparse',kwargs=dict(initial_scale=3.),group='greedy'),
            dict(id='greedy_ceiling',kwargs=dict(ceiling=.85),group='greedy'),
            dict(id='sampled_quad',kwargs=dict(kind='sampled'),group='sampled'),
            dict(id='sampled_ellipse',kwargs=dict(kind='sampled',geometry='ellipsoid',dimension=20),group='sampled'),
            dict(id='greedy_pool512',kwargs=dict(fixed_prompts=True,batch_size=512),group='fixed_pool')]


def variants():
    def v(i,label,**params):return dict(id=i,label=label,params=params)
    return [
        v('iso_fast','λ=1，β=.9，4方向，固定σ',lambda_mode='isotropic',sigma_policy='fixed',beta=.9),
        v('iso_slow','λ=1，β=.98，4方向，固定σ',lambda_mode='isotropic',sigma_policy='fixed'),
        v('iso_two','λ=1，β=.98，2方向×2题，固定σ',lambda_mode='isotropic',sigma_policy='fixed',directions=2),
        v('iso_one','λ=1，β=.98，1方向×4题，固定σ',lambda_mode='isotropic',sigma_policy='fixed',directions=1),
        v('cos_fixed','原始cos，β=.98，固定σ',lambda_mode='momentum',lambda_max=4.,sigma_policy='fixed'),
        v('naive_copy','快速cos与σ控制，小样本直接更新',lambda_mode='momentum',lambda_max=4.,beta=.9,cosine_lag=10,
          shape_min_hold=1,shape_max_hold=10,lambda_rise=1.,sigma_samples=2,sigma_change=1.5,uncertainty_floor=False),
        v('iso_radius32','λ=1，32个中心样本后调整σ',lambda_mode='isotropic'),
        v('cos_radius32','原始cos，32样本σ控制',lambda_mode='momentum',lambda_max=4.),
        v('debiased_cos','扣除EMA相关基线的cos，32样本σ',lambda_mode='debiased',lambda_max=4.),
        v('blocks_cap4','不重叠梯度块，λ≤4，32样本σ',lambda_mode='blocks',lambda_max=4.),
        v('blocks_cap2','不重叠梯度块，λ≤2，32样本σ',lambda_mode='blocks',lambda_max=2.),
        v('blocks_slow','64步梯度块，λ≤4，64样本σ',lambda_mode='blocks',lambda_max=4.,direction_block=64,sigma_samples=64),
        v('iso_radius64','λ=1，64个中心样本后调整σ',lambda_mode='isotropic',sigma_samples=64),
    ]


def run_eight(problem,seeds,rates,config,diagnostics=False,null=False):
    shape=(len(rates),len(seeds));d=problem.d;steps=config['rounds']
    x=np.broadcast_to(problem.initial(seeds),shape+(d,)).copy()
    state=EightRolloutES(x,np.asarray(rates)[:,None],config['sigma0'],**{k:v for k,v in config.items() if k not in ['sigma0','rounds']})
    streams=[[np.random.default_rng(np.random.SeedSequence([s,k])) for s in seeds] for k in [31,47,59,67]]
    directions,prompts,outcomes,pool_rngs=streams
    if problem.fixed_prompts:
        pool_types=np.stack([r.integers(0,problem.types,size=512) for r in pool_rngs])
        pool_thresholds=np.stack([r.random(512) for r in pool_rngs])
    loss=np.empty((steps+1,)+shape);loss[0]=problem.gap(x)
    trace={key:[] for key in ['lambda_used','sigma_used','cosine','block_quality','momentum_norm','zero_difference']}
    trace_t=[];sums={k:np.zeros(shape) for k in ['lambda_used','refresh','zero_difference','audit','lambda_gt_1_1']}
    count=0;alive=np.ones(shape,dtype=bool)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        for t in range(steps):
            z=np.stack([r.normal(size=(4,d)) for r in directions])
            points,contexts=state.ask(np.broadcast_to(z[None],shape+(4,d)))
            if problem.fixed_prompts:
                indices=np.stack([r.integers(0,512,size=4) for r in prompts])
                types=np.take_along_axis(pool_types,indices,axis=1)
                uniforms=np.take_along_axis(pool_thresholds,indices,axis=1)
                if problem.kind=='sampled':uniforms=np.stack([r.random(8) for r in outcomes])
            else:
                types=np.stack([r.integers(0,problem.types,size=4) for r in prompts])
                uniforms=np.stack([r.random(4 if problem.kind=='greedy' else 8) for r in outcomes])
            p=problem.probabilities(points)
            p=np.take_along_axis(p,types[:,contexts][None,...,None],axis=-1)[...,0]
            threshold=uniforms[:,contexts] if problem.kind=='greedy' else uniforms
            if null:p=np.full_like(p,.5)
            rewards=(threshold[None]<p).astype(float)
            B=state.pairs
            metric=dict(state.metric,zero_difference=np.mean(rewards[...,:B]==rewards[...,B:2*B],axis=-1),
                        lambda_gt_1_1=(state.lam>1.1).astype(float))
            if t>=config.get('warmup',64):
                for k in sums:sums[k]+=metric[k]
                count+=1
            if diagnostics and t%10==0:
                for k in trace:trace[k].append(np.where(alive,metric[k],np.nan))
                trace_t.append(t)
            state.tell(rewards)
            value=problem.gap(state.x)
            alive&=np.isfinite(value)&np.all(np.isfinite(state.x),axis=-1)&(np.linalg.norm(state.x,axis=-1)<1e6)
            loss[t+1]=np.where(alive,value,np.inf)
            for k in ['x','m','corrected_m']:setattr(state,k,np.where(alive[...,None],getattr(state,k),0.))
    assert state.rollouts==8*steps
    stats={k:v/count for k,v in sums.items()};stats['final_sigma']=state.sigma;stats['final_x']=state.x
    stats['rollouts']=np.full(shape,state.rollouts)
    if diagnostics:trace={k:np.stack(v) for k,v in trace.items()};trace['trace_t']=np.array(trace_t)
    else:trace={}
    return loss,stats,trace


def choose(rows):
    fewest=min(r['failures'] for r in rows);rs=[r for r in rows if r['failures']==fewest]
    best=min(r['tail_log'] for r in rs)
    return min([r for r in rs if r['tail_log']<=best+.03],key=lambda r:r['auc_log'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['calibration','test','all'],default='all')
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    root=Path('eight_rollout_results');root.mkdir(exist_ok=True)
    for sub in ['calibration','test']:(root/sub).mkdir(exist_ok=True)
    ms=variants();byid={m['id']:m for m in ms}
    extras=[dict(id=f'iso_best_{d}',label=f'λ=1，{d}方向，独立校准固定σ',params=byid[source]['params'],source=source)
            for d,source in [(4,'iso_slow'),(2,'iso_two'),(1,'iso_one')]]
    cfg=dict(base=dict(rounds=4000,sigma0=.1,warmup=64),cases=cases(),methods=ms+extras,
             calibration_seeds=list(range(51000,51008)),test_seeds=list(range(53000,53016)),
             lr_grid=[float(2.**i) for i in range(-8,4)],fixed_sigmas=[.1,.3,1.,3.],
             budget=dict(rollouts_per_round=8,total_rollouts=32000,parameter_updates=4000),
             definition='One rollout is ONE scalar reward from ONE generated answer; no hidden prompt batch. Audits use 3 pairs plus 2 centers.',
             prior_budget='Previous usual reward study used 16 pairs x 2 signs x 64 prompts = 2048 rollouts per round.',
             fairness='Primary methods tune LR on the same 8 seeds and grid. Strong fixed-radius baselines additionally tune four sigmas. Common-LR mode uses the beta=.98 isotropic fixed-.1 baseline rate.')
    if args.resume and (root/'config.json').exists():
        prior=json.loads((root/'config.json').read_text(encoding='utf-8'))
        assert prior==cfg,'Configuration changed; use a new output directory or explicit new study'
    (root/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    begin=time.perf_counter()
    def evaluate(path,case,m,seeds,rates,sigma,diagnostics=False):
        options=dict(cfg['base'],**m['params']);options['sigma0']=sigma
        meta=json.dumps(dict(case=case,options=options,seeds=seeds,rates=list(rates)),sort_keys=True)
        if args.resume and path.exists():
            with np.load(path) as z:
                assert str(z['metadata'])==meta,path
                return z['losses'],{k[5:]:z[k] for k in z.files if k.startswith('stat_')}
        loss,stats,tr=run_eight(RewardToy(**case['kwargs']),seeds,rates,options,diagnostics)
        np.savez_compressed(path,losses=loss,seeds=seeds,rates=rates,metadata=meta,
                            **{'stat_'+k:v for k,v in stats.items()},**{'trace_'+k:v.astype(np.float32) for k,v in tr.items()})
        return loss,stats
    if args.phase in ['calibration','all']:
        selected={};common={};rows=[]
        for case in cfg['cases']:
            rates=np.array(cfg['lr_grid'])*(.25 if case['kwargs'].get('geometry')=='valley' else 1.)
            for m in ms:
                loss,_=evaluate(root/'calibration'/f"{case['id']}__{m['id']}.npz",case,m,cfg['calibration_seeds'],rates,.1)
                records=[dict(case=case['id'],id=m['id'],lr=float(lr),sigma=.1,**measure(loss[:,i],4)) for i,lr in enumerate(rates)]
                best=choose(records);selected[case['id']+'__'+m['id']]={k:best[k] for k in ['lr','sigma']}
                if m['id']=='iso_slow':common[case['id']]=best['lr']
                rows.extend(dict(r,selected=r is best) for r in records)
            for m in extras:
                records=[]
                for sigma in cfg['fixed_sigmas']:
                    path=root/'calibration'/f"{case['id']}__{m['id']}__s{sigma}.npz"
                    if sigma==.1:path=root/'calibration'/f"{case['id']}__{m['source']}.npz"
                    loss,_=evaluate(path,case,m,cfg['calibration_seeds'],rates,sigma)
                    records.extend(dict(case=case['id'],id=m['id'],lr=float(lr),sigma=sigma,**measure(loss[:,i],4)) for i,lr in enumerate(rates))
                best=choose(records);selected[case['id']+'__'+m['id']]={k:best[k] for k in ['lr','sigma']}
                rows.extend(dict(r,selected=r is best) for r in records)
            write_csv(root/'calibration_summary.csv',rows)
            (root/'selected_settings.json').write_text(json.dumps(dict(selected=selected,common_lr=common),indent=2),encoding='utf-8')
            print('CAL',case['id'],'shared LR',common[case['id']],'seconds',round(time.perf_counter()-begin,1),flush=True)
        eligible=['cos_radius32','debiased_cos','blocks_cap4','blocks_cap2','blocks_slow']
        ranking=[]
        for identifier in eligible:
            rs=[r for r in rows if r['id']==identifier and r['selected']]
            ranking.append(dict(id=identifier,failures=sum(r['failures'] for r in rs),score=float(np.mean([r['score'] for r in rs]))))
        best=min(ranking,key=lambda r:(r['failures'],r['score']))['id']
        (root/'adaptive_selection.json').write_text(json.dumps(dict(selected=best,ranking=ranking,source='calibration only'),indent=2))
        print('SELECTED BEFORE TEST',best,flush=True)
    if args.phase in ['test','all']:
        selection=json.loads((root/'selected_settings.json').read_text());rows=[]
        for case in cfg['cases']:
            for m in cfg['methods']:
                setting=selection['selected'][case['id']+'__'+m['id']]
                rates=[selection['common_lr'][case['id']],setting['lr']]
                loss,stats=evaluate(root/'test'/f"{case['id']}__{m['id']}.npz",case,m,cfg['test_seeds'],rates,setting['sigma'],True)
                ceiling=case['kwargs'].get('ceiling',1.)
                for i,mode in enumerate(['common','tuned']):
                    rows.append(dict(case=case['id'],id=m['id'],mode=mode,lr=rates[i],sigma0=setting['sigma'],
                        final_reward=ceiling-float(np.median(loss[-1,i])),mean_lambda=float(np.mean(stats['lambda_used'][i])),
                        final_sigma=float(np.median(stats['final_sigma'][i])),mean_k=1/max(float(np.mean(stats['refresh'][i])),1e-30),
                        zero_difference=float(np.mean(stats['zero_difference'][i])),audit_fraction=float(np.mean(stats['audit'][i])),
                        successes_regret_001=int(np.sum(loss[-1,i]<=.01)),**measure(loss[:,i],4)))
            write_csv(root/'test_summary.csv',rows)
            print('TEST',case['id'],'seconds',round(time.perf_counter()-begin,1),flush=True)
    (root/f'runtime_{args.phase}.json').write_text(json.dumps(dict(seconds=time.perf_counter()-begin)))


if __name__=='__main__':main()
