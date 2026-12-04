"""Equal-cost comparison of relaxed shape rules with fresh held-out seeds.

Unchanged controls reuse their EXACT 210-candidate calibration data. All new
methods receive the same grid and seeds. A single candidate is nominated from
calibration before any tests; all candidate test outcomes remain in the report.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,hashlib,json,shutil,time
import numpy as np
from batch_ellipsoid_es import BatchEllipsoidES,DEFAULTS
from alignment_validated_es import ValidatedEllipsoidES
from relaxed_alignment_es import RelaxedEllipsoidES
from rl_reward_toys import RewardToy
from study_batch_ellipsoid import cases,true_gradient
from robust_lambda_search import measure,write_csv
from study_eight_rollouts import choose

ROOT=Path('batch_ellipsoid_results/relaxed_optimizer')
CONTROLS=['iso','cos4','fresh4','validated4']
NEW=['loose0','hold0','window8','guard4'];PRIMARY=CONTROLS+NEW
MATCHED={**{f'iso_for_{m}':m for m in ['cos4']+NEW},'guard_no_veto':'guard4'}
SOURCE_FILES=['study_relaxed_optimizer.py','relaxed_alignment_es.py','alignment_validated_es.py',
    'batch_ellipsoid_es.py','rl_reward_toys.py','study_batch_ellipsoid.py',
    'robust_lambda_search.py','study_eight_rollouts.py','es_experiment.py']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def config():
    return dict(regimes=[dict(id='b64',pairs=8,prompts=4,budget=32768,calibration_source='b64'),
        dict(id='b256',pairs=32,prompts=4,budget=32768,calibration_source='b256_long'),
        dict(id='b256_long',pairs=32,prompts=4,budget=131072,calibration_source='b256_long')],
        cases=cases(),primary=PRIMARY,new=NEW,matched=MATCHED,betas=[0.,.9,.98],
        lr_grid=[float(2.**i) for i in range(-7,7)],sigma_grid=[.03,.1,.3,1.,3.],
        cal_seeds=list(range(101000,101004)),test_seeds=list(range(117000,117064)),
        source_sha256={f:sha(f) for f in SOURCE_FILES},
        policy='Equal 210 beta/LR/sigma candidates x four calibration seeds per primary method. Unchanged controls reuse identical previous calibration, not previous test outcomes. All tests use NEW seeds 117000..117063.',
        candidate_selection='Before testing, nominate ONE relaxed rule using the mean selected calibration (tail_log + .15*auc_log) over all 24 case/regime cells; no selection by held-out performance.',
        fairness='Identical directions, prompts, iterations and total scalar rewards within each regime. No true gradient in optimization.',
        prefix_reuse='Short b256 calibration reads only first 128 updates of long curves. Tests use separately selected short-horizon settings.',
        pooling_note='Window pools WITHIN-BATCH cross-products for a fixed candidate axis. No cross-time gradient products. It targets average energies along a changing trajectory; jackknife error sums, drift discounts and soft mapping are heuristic.')

def factory(x,rates,sigmas,regime,method,beta):
    opts=dict(DEFAULTS,pairs=regime['pairs'],prompts=regime['prompts'],beta=beta,lambda_max=4.)
    if method in ['validated4','loose0']:
        opts.update(margin=.5 if method=='validated4' else 0.,shape_interval=4,reset_opposed=False)
        state=ValidatedEllipsoidES(x,rates,sigmas,**opts)
    elif method in ['hold0','window8','guard4','guard_no_veto']:
        opts.update(mode={'hold0':'hold','window8':'window'}.get(method,'guard'),interval=4,window=8,veto=method!='guard_no_veto')
        state=RelaxedEllipsoidES(x,rates,sigmas,**opts)
    else:
        opts['shape']='cosine' if method=='cos4' else 'fresh' if method=='fresh4' else 'isotropic'
        state=BatchEllipsoidES(x,rates,sigmas,**opts)
    return state,opts

def run(toy,seeds,rates,sigmas,regime,method,beta,diagnostics=False):
    D=regime['pairs'];N=regime['prompts'];steps=regime['budget']//(2*D*N)
    shape=(len(rates),len(seeds));x=np.broadcast_to(toy.initial(seeds),shape+(toy.d,)).copy()
    state,opts=factory(x,np.asarray(rates)[:,None],np.asarray(sigmas)[:,None],regime,method,beta)
    streams=[[np.random.default_rng(np.random.SeedSequence([s,k])) for s in seeds] for k in [131,147,159]]
    directions,prompts,outcomes=streams
    losses=np.empty((steps+1,)+shape);losses[0]=toy.gap(x);alive=np.ones(shape,dtype=bool)
    keys=['lambda','isotropic','active','quality','q_safe','veto','shape_event','true_alignment']
    stats={k:np.zeros(shape) for k in keys};trace={k:[] for k in keys};trace['rollouts']=[]
    count=0;stride=max(1,steps//256)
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
            lam=state.lam.copy();q=np.zeros(shape)
            if diagnostics:
                g=true_gradient(toy,state.x);q=(np.sum(g*state.axis,axis=-1)/np.maximum(np.linalg.norm(g,axis=-1),1e-30))**2
            metric=dict(lambda_=lam,isotropic=(lam<=1.01).astype(float),active=(lam>1.1).astype(float),true_alignment=q)
            metric['lambda']=metric.pop('lambda_');state.tell(*rewards);e=getattr(state,'evidence',{})
            metric.update(quality=e.get('quality',np.zeros(shape)),q_safe=e.get('q_lower',np.zeros(shape)),
                veto=state.metrics.get('veto',np.zeros(shape)),shape_event=state.metrics.get('shape_event',np.zeros(shape)))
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

def save_run(path,case,regime,method,beta,seeds,rates,sigmas,resume,diagnostics=False):
    encoded=json.dumps(dict(case=case,regime=regime,method=method,beta=beta,seeds=seeds,rates=list(rates),sigmas=list(sigmas)),sort_keys=True)
    if resume and path.exists():
        with np.load(path) as z:
            assert str(z['metadata'])==encoded,path
            return z['losses'],{k[5:]:z[k] for k in z.files if k.startswith('stat_')}
    loss,stats,tr,opts=run(RewardToy(**case['kwargs']),seeds,rates,sigmas,regime,method,beta,diagnostics)
    np.savez_compressed(path,losses=loss,seeds=seeds,rates=rates,sigmas=sigmas,metadata=encoded,options=json.dumps(opts),
        rollouts=regime['budget'],**{'stat_'+k:v for k,v in stats.items()},**{'trace_'+k:v.astype(np.float32) for k,v in tr.items()})
    return loss,stats

def import_controls(c,source):
    old=json.loads((source/'config.json').read_text())
    for key in ['regimes','cases','betas','lr_grid','sigma_grid','cal_seeds']:assert old[key]==c[key],key
    for file,digest in old['source_sha256'].items():assert sha(file)==digest,file
    records=[]
    for reg in ['b64','b256_long']:
        for case in c['cases']:
            for method in CONTROLS:
                for beta in c['betas']:
                    name=f'{reg}__{case["id"]}__{method}__beta{beta}.npz'
                    src=source/'calibration'/name;dst=ROOT/'calibration'/name
                    if not dst.exists():shutil.copy2(src,dst)
                    assert sha(src)==sha(dst)
                    records.append(dict(file=f'calibration/{name}',sha256=sha(dst)))
    (ROOT/'control_calibration_provenance.json').write_text(json.dumps(dict(original_configuration=old,files=records,
        note='Only unchanged control calibration is reused; no previous tests were copied.'),indent=2))
    print('Imported',len(records),'unchanged control calibration archives',flush=True)

def calibrate(c,regime,chosen,resume):
    begin=time.perf_counter();horizons=[r for r in c['regimes'] if r['calibration_source']==regime['id']]
    for case in [q for q in c['cases'] if not chosen or q['id'] in chosen]:
        rows=[];settings={};grid=np.asarray(c['lr_grid'])*(.125 if case['kwargs'].get('geometry')=='valley' else 1.)
        rates=np.tile(grid,len(c['sigma_grid']));sigmas=np.repeat(c['sigma_grid'],len(grid))
        for method in PRIMARY:
            candidates={r['id']:[] for r in horizons}
            for beta in c['betas']:
                path=ROOT/'calibration'/f'{regime["id"]}__{case["id"]}__{method}__beta{beta}.npz'
                loss,_=save_run(path,case,regime,method,beta,c['cal_seeds'],rates,sigmas,resume)
                for r in horizons:
                    steps=r['budget']//(2*r['pairs']*r['prompts'])
                    for col,(eta,sigma) in enumerate(zip(rates,sigmas)):
                        candidates[r['id']].append(dict(regime=r['id'],case=case['id'],method=method,beta=beta,lr=float(eta),sigma=float(sigma),
                            source=path.relative_to(ROOT).as_posix(),column=col,prefix_steps=steps,
                            **measure(loss[:steps+1,col],r['pairs']*r['prompts'])))
            for r in horizons:
                best=choose(candidates[r['id']]);settings[f'{r["id"]}__{case["id"]}__{method}']={k:best[k] for k in ['beta','lr','sigma']}
                rows.extend(dict(row,selected=row is best) for row in candidates[r['id']])
            print('CAL',regime['id'],case['id'],method,'seconds',round(time.perf_counter()-begin,1),flush=True)
        stem=f'{regime["id"]}__{case["id"]}'
        write_csv(ROOT/f'calibration_{stem}.csv',rows)
        (ROOT/f'settings_{stem}.json').write_text(json.dumps(settings,indent=2))
    print('CALIBRATION SHARD COMPLETE',regime['id'],chosen,flush=True)

def freeze(c):
    rows=[];settings={};bounds=[]
    for source in ['b64','b256_long']:
        for case in c['cases']:
            stem=f'{source}__{case["id"]}';rs=read(ROOT/f'calibration_{stem}.csv')
            assert len(rs)==len(PRIMARY)*210*(2 if source=='b256_long' else 1)
            rows.extend(rs);settings.update(json.loads((ROOT/f'settings_{stem}.json').read_text()))
    selected=[r for r in rows if r['selected']=='True'];assert len(selected)==3*8*len(PRIMARY)
    for r in selected:
        q=next(q for q in c['cases'] if q['id']==r['case']);grid=np.asarray(c['lr_grid'])*(.125 if q['kwargs'].get('geometry')=='valley' else 1.)
        if float(r['lr']) in [grid[0],grid[-1]] or float(r['sigma']) in [c['sigma_grid'][0],c['sigma_grid'][-1]]:bounds.append(r)
    scores={m:float(np.mean([float(r['tail_log'])+.15*float(r['auc_log']) for r in selected if r['method']==m])) for m in NEW}
    nominee=min(scores,key=scores.get);sp=ROOT/'settings.json';sp.write_text(json.dumps(settings,indent=2));write_csv(ROOT/'calibration_summary.csv',rows)
    result=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),settings_sha256=sha(sp),source_sha256=c['source_sha256'],
        nominee=nominee,nomination_scores=scores,boundary_selections=bounds,selected_calibration_failures=sum(int(r['failures']) for r in selected))
    (ROOT/'frozen.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

def test(c,regime,resume,matched=False):
    begin=time.perf_counter();f=json.loads((ROOT/'frozen.json').read_text());assert sha(ROOT/'settings.json')==f['settings_sha256']
    settings=json.loads((ROOT/'settings.json').read_text());folder='matched' if matched else 'test';methods=MATCHED if matched else PRIMARY;rows=[]
    for case in c['cases']:
        for method in methods:
            parent=MATCHED[method] if matched else method;st=settings[f'{regime["id"]}__{case["id"]}__{parent}']
            loss,stats=save_run(ROOT/folder/f'{regime["id"]}__{case["id"]}__{method}.npz',case,regime,method,st['beta'],c['test_seeds'],[st['lr']],[st['sigma']],resume,True)
            rows.append(dict(regime=regime['id'],case=case['id'],method=method,parent=parent,**st,
                **measure(loss[:,0],regime['pairs']*regime['prompts']),**{'mean_'+k:float(v.mean()) for k,v in stats.items()}))
        write_csv(ROOT/f'{folder}_{regime["id"]}.csv',rows)
        print(folder.upper(),regime['id'],case['id'],'seconds',round(time.perf_counter()-begin,1),flush=True)
    (ROOT/f'runtime_{folder}_{regime["id"]}.json').write_text(json.dumps(dict(seconds=time.perf_counter()-begin)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['init','calibration','freeze','test','matched'],required=True)
    ap.add_argument('--regime',choices=['b64','b256','b256_long']);ap.add_argument('--cases',nargs='*');ap.add_argument('--resume',action='store_true')
    ap.add_argument('--import-controls',type=Path);a=ap.parse_args();c=config()
    ROOT.mkdir(parents=True,exist_ok=True)
    for p in ['calibration','test','matched']:(ROOT/p).mkdir(exist_ok=True)
    cp=ROOT/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==c,'Source/configuration changed after initialization'
    else:cp.write_text(json.dumps(c,indent=2))
    if a.phase=='init':
        if a.import_controls:import_controls(c,a.import_controls)
        print('INIT PASS',PRIMARY,c['test_seeds'][0],c['test_seeds'][-1]);return
    if a.phase=='freeze':freeze(c);return
    regime=next(r for r in c['regimes'] if r['id']==a.regime)
    if a.phase=='calibration':
        assert a.regime==regime['calibration_source'];calibrate(c,regime,a.cases,a.resume)
    else:test(c,regime,a.resume,a.phase=='matched')
if __name__=='__main__':main()
