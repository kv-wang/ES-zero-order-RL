"""Recompute every summary from raw runs; paired bootstrap on held-out seeds."""
from pathlib import Path
import hashlib,json
import numpy as np
from study_relaxed_optimizer import ROOT,read
from robust_lambda_search import measure,write_csv

c=json.loads((ROOT/'config.json').read_text());f=json.loads((ROOT/'frozen.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for file,digest in c['source_sha256'].items():assert sha(file)==digest,file
assert sha(ROOT/'settings.json')==f['settings_sha256'];settings=json.loads((ROOT/'settings.json').read_text())
assert not set(c['cal_seeds'])&set(c['test_seeds'])
provenance=json.loads((ROOT/'control_calibration_provenance.json').read_text())
for r in provenance['files']:assert sha(ROOT/r['file'])==r['sha256']
calrows=read(ROOT/'calibration_summary.csv');sources={}
for r in calrows:sources.setdefault(r['source'],[]).append(r)
for source,rs in sources.items():
    with np.load(ROOT/source) as z:
        np.testing.assert_array_equal(z['seeds'],c['cal_seeds']);loss=z['losses'];meta=json.loads(str(z['metadata']))
        assert len(loss)-1==meta['regime']['budget']//(2*meta['regime']['pairs']*meta['regime']['prompts'])
        for r in rs:
            col=int(r['column']);steps=int(r['prefix_steps']);reg=next(q for q in c['regimes'] if q['id']==r['regime'])
            assert float(z['rates'][col])==float(r['lr']) and float(z['sigmas'][col])==float(r['sigma'])
            for key,value in measure(loss[:steps+1,col],reg['pairs']*reg['prompts']).items():
                np.testing.assert_allclose(float(r[key]),value,rtol=1e-12,atol=1e-12)
selected=[r for r in calrows if r['selected']=='True']
scores={m:float(np.mean([float(r['tail_log'])+.15*float(r['auc_log']) for r in selected if r['method']==m])) for m in c['new']}
assert scores==f['nomination_scores'] and min(scores,key=scores.get)==f['nominee']

curves={};summaries=[];matched=[];lookup={}
for reg in c['regimes']:
    for phase,methods in [('test',c['primary']),('matched',c['matched'])]:
        rs=read(ROOT/f'{phase}_{reg["id"]}.csv');assert len(rs)==len(methods)*len(c['cases'])
        for r in rs:
            key=(reg['id'],r['case'],r['method']);parent=c['matched'][r['method']] if phase=='matched' else r['method']
            st=settings[f'{reg["id"]}__{r["case"]}__{parent}']
            with np.load(ROOT/phase/('__'.join(key)+'.npz')) as z:
                loss=z['losses'][:,0];curves[key]=loss;np.testing.assert_array_equal(z['seeds'],c['test_seeds'])
                assert loss.shape==(reg['budget']//(2*reg['pairs']*reg['prompts'])+1,len(c['test_seeds']))
                assert int(z['rollouts'])==reg['budget'];meta=json.loads(str(z['metadata']));opts=json.loads(str(z['options']))
                assert meta['regime']==reg and opts['pairs']==reg['pairs'] and opts['prompts']==reg['prompts']
                assert meta['beta']==st['beta'] and list(z['rates'])==[st['lr']] and list(z['sigmas'])==[st['sigma']]
                for name in z.files:
                    if name.startswith('stat_'):np.testing.assert_allclose(float(r['mean_'+name[5:]]),z[name][0].mean(),rtol=1e-12,atol=1e-12)
            for name,value in measure(loss,reg['pairs']*reg['prompts']).items():np.testing.assert_allclose(float(r[name]),value,rtol=1e-12,atol=1e-12)
            lookup[key]=r
        (summaries if phase=='test' else matched).extend(rs)

n=len(c['test_seeds']);indices=np.random.default_rng(119517).integers(n,size=(20000,n))
groups=dict(all=c['cases'],greedy=[q for q in c['cases'] if q['kwargs'].get('kind','greedy')=='greedy'],
    sampled=[q for q in c['cases'] if q['kwargs'].get('kind')=='sampled'],high80=[q for q in c['cases'] if q['kwargs'].get('dimension')==80])
def compare(rid,method,reference,cs,**fields):
    a=np.stack([curves[rid,q['id'],method] for q in cs]);b=np.stack([curves[rid,q['id'],reference] for q in cs])
    delta=np.log(np.clip(a,1e-12,1e12))-np.log(np.clip(b,1e-12,1e12))
    cluster=delta[:,-1].mean(axis=0);boot=cluster[indices].mean(axis=1);lo,hi=np.exp(np.quantile(boot,[.025,.975]))
    return dict(regime=rid,method=method,reference=reference,**fields,ratio=float(np.exp(cluster.mean())),ci_low=float(lo),ci_high=float(hi),
        curve_ratio=float(np.exp(delta[:,1:].mean())),win_fraction=float((delta[:,-1]<0).mean()),runs=int(len(cs)*n))

comparisons=[];details=[];shapes=[];shape_details=[];veto=[]
for reg in c['regimes']:
    rid=reg['id']
    for method in c['primary']:
        for ref in ['iso','cos4','validated4']:
            for group,cs in groups.items():comparisons.append(compare(rid,method,ref,cs,group=group))
        for case in c['cases']:
            details.append(dict(lookup[rid,case['id'],method],**compare(rid,method,'iso',[case],case=case['id'])))
    for ref,parent in c['matched'].items():
        target=veto if ref=='guard_no_veto' else shapes
        for group,cs in groups.items():target.append(compare(rid,parent,ref,cs,group=group))
        for case in c['cases']:shape_details.append(compare(rid,parent,ref,[case],case=case['id']))
write_csv(ROOT/'comparisons.csv',comparisons);write_csv(ROOT/'case_comparisons.csv',details)
write_csv(ROOT/'shape_comparisons.csv',shapes);write_csv(ROOT/'shape_cases.csv',shape_details)
write_csv(ROOT/'veto_comparisons.csv',veto);write_csv(ROOT/'test_summary.csv',summaries);write_csv(ROOT/'matched_summary.csv',matched)
nullrows=read(ROOT/'null_summary.csv');assert len(nullrows)==64
with np.load(ROOT/'null_raw.npz') as z:
    for r in nullrows:
        key=f"d{r['dimension']}_b{r['directions']}_beta{r['beta']}_{r['method']}";values=z[key]
        assert values.shape==(3,64)
        for index,name in enumerate(['mean_lambda','active_fraction','veto_fraction']):
            np.testing.assert_allclose(float(r[name]),values[index].mean(),rtol=1e-12,atol=1e-12)
        assert int(r['rollouts_per_run'])==128*2*int(r['directions'])*4
audit=dict(status='PASS',primary_runs=len(summaries)*n,matched_runs=len(matched)*n,calibration_archives=len(sources),
    total_calibration_runs=sum(r['regime']!='b256' for r in calrows)*len(c['cal_seeds']),
    reused_control_archives=len(provenance['files']),null_runs=len(nullrows)*64,nominee=f['nominee'],frozen_sources_valid=True,
    raw_summaries_recomputed=True,equal_batches_and_budgets=True,unseen_test_seeds=True,
    primary_failures=sum(int(r['failures']) for r in summaries),matched_failures=sum(int(r['failures']) for r in matched),
    boundary_selections=f['boundary_selections'],limitations=[
        'Four calibration seeds, fixed eight toy geometries; bootstrap conditions on chosen settings and tasks.',
        'All intervals nominal 95%, unadjusted multiple comparisons. Candidate nominated on calibration before tests.',
        'Window pools average within-batch moments along a drifting trajectory, not a certified estimate of current gradient alignment.',
        'Online lambda only; beta, learning rate and sigma are independently calibrated then fixed.'])
(ROOT/'audit.json').write_text(json.dumps(audit,indent=2))
for r in comparisons:
    if r['reference']=='iso' and r['group']=='all' and r['method']!='iso':print(r)
print('AUDIT',audit['status'],'NOMINEE',f['nominee'],'RUNS',audit['primary_runs'],audit['matched_runs'])
