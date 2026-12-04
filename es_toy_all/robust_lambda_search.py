"""Search robust lambda controllers using common learning rates and stress tests."""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
from es_experiment import Problem, run


def candidates():
    defaults=dict(method='adaptive',lambda_rule='axis_squared',lambda_max=16,
                  update_interval=10,cosine_lag=10,lambda_rise_rate=1.0,
                  confidence_mode='none',normalize_estimator_gain=False,
                  lambda_controller='cosine',eligible_lambda=True)
    specs=[
        ('isotropic','λ=1',dict(method='sigma_only',lambda_max=1)),
        ('axis16','上一轮 c²，上限16',{}),
        ('axis4','c²，上限4',dict(lambda_max=4)),
        ('fixed4','固定λ=4',dict(method='fixed_shape',lambda_max=4)),
        ('slow_axis4','c²，上限4，缓升快降',dict(lambda_max=4,lambda_rise_rate=.3)),
        ('split_axis8','子batch一致性 × c²，上限8',dict(lambda_max=8,confidence_mode='split',lambda_rise_rate=.3)),
        ('split_positive8','子batch一致性 × 正cos²，上限8',dict(lambda_rule='power',lambda_max=8,confidence_mode='split',lambda_rise_rate=.3)),
        ('split_spectral3','一致性门控，平行增益≤3',dict(lambda_rule='power',confidence_mode='split',lambda_rise_rate=.3,parallel_gain_cap=3)),
        ('sensitivity05','梯度敏感度，τ=0.5',dict(lambda_controller='sensitivity',sensitivity_budget=.5,lambda_rise_rate=.5)),
        ('sensitivity1','梯度敏感度，τ=1',dict(lambda_controller='sensitivity',sensitivity_budget=1.0,lambda_rise_rate=.5)),
        ('sensitivity2','梯度敏感度，τ=2',dict(lambda_controller='sensitivity',sensitivity_budget=2.0,lambda_rise_rate=.5)),
        ('sensitivity1_cos','敏感度τ=1，加正cos门控',dict(lambda_controller='sensitivity',sensitivity_budget=1.0,lambda_rise_rate=.5,sensitivity_cosine_gate=True)),
        ('sensitivity1_no_conf','敏感度τ=1，不加一致性门控',dict(lambda_controller='sensitivity',sensitivity_budget=1.0,lambda_rise_rate=.5,confidence_power=0)),
        ('sensitivity1_no_margin','敏感度τ=1，不加噪声余量',dict(lambda_controller='sensitivity',sensitivity_budget=1.0,lambda_rise_rate=.5,sensitivity_noise_margin=0)),
        ('axis16_normalized','旧c²方案 + 估计器增益归一化',dict(normalize_estimator_gain=True,eligible_lambda=False)),
        ('sensitivity1_normalized','敏感度τ=1 + 估计器增益归一化',dict(lambda_controller='sensitivity',sensitivity_budget=1.0,lambda_rise_rate=.5,normalize_estimator_gain=True,eligible_lambda=False)),
        ('momentum_sensitivity05','校正momentum敏感度，τ=0.5',dict(lambda_controller='sensitivity',sensitivity_signal='corrected_momentum',sensitivity_budget=.5,lambda_rise_rate=.5)),
        ('momentum_sensitivity1','校正momentum敏感度，τ=1',dict(lambda_controller='sensitivity',sensitivity_signal='corrected_momentum',sensitivity_budget=1.0,lambda_rise_rate=.5)),
        ('momentum_sensitivity2','校正momentum敏感度，τ=2',dict(lambda_controller='sensitivity',sensitivity_signal='corrected_momentum',sensitivity_budget=2.0,lambda_rise_rate=.5)),
        ('raw_momentum_sensitivity1','直接使用参数更新momentum，τ=1',dict(lambda_controller='sensitivity',sensitivity_signal='raw_momentum',sensitivity_budget=1.0,lambda_rise_rate=.5)),
        ('momentum_sensitivity1_no_conf','校正momentum敏感度，不加一致性门控',dict(lambda_controller='sensitivity',sensitivity_signal='corrected_momentum',sensitivity_budget=1.0,lambda_rise_rate=.5,confidence_power=0)),
        ('momentum_sensitivity1_no_margin','校正momentum敏感度，不加噪声余量',dict(lambda_controller='sensitivity',sensitivity_signal='corrected_momentum',sensitivity_budget=1.0,lambda_rise_rate=.5,sensitivity_noise_margin=0)),
    ]
    return [dict(defaults,**{'id':i,'label':label},**overrides) for i,label,overrides in specs]


def cases():
    names=['sphere','ellipsoid','rosenbrock','quartic','minibatch_regression','noisy_sphere']
    base=[dict(id=n,problem=n,pairs=16,kwargs={},stress=False) for n in names]
    return base+[
        dict(id='sphere100_B8',problem='sphere',pairs=8,kwargs=dict(dimension=100),stress=True),
        dict(id='ellipsoid60_k1000',problem='ellipsoid',pairs=16,kwargs=dict(dimension=60,condition_number=1000,setup_seed=7821),stress=True),
        dict(id='rosenbrock20_wide',problem='rosenbrock',pairs=16,kwargs=dict(dimension=20,initial_scale=2),stress=True),
        dict(id='quartic60_B8',problem='quartic',pairs=8,kwargs=dict(dimension=60),stress=True),
        dict(id='regression50_data16_B8',problem='minibatch_regression',pairs=8,kwargs=dict(dimension=50,data_batch_size=16,setup_seed=7821),stress=True),
        dict(id='noise003_B8',problem='noisy_sphere',pairs=8,kwargs=dict(observation_noise=.03),stress=True),
    ]


def write_csv(path, rows):
    if rows:
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def clean_inherited_metadata(base):
    """Remove descriptions of the old study, without changing run parameters."""
    for key in ['tune_seeds', 'methods', 'problems', 'checks', 'tuning_rule']:
        base.pop(key, None)
    base['budget_note'] = ('2*pairs training oracle calls per step; full-objective diagnostics are excluded and true gradients never drive updates. '
                          'Regression data-batch sizes are 64 in the original task and 16 in the stress task.')
    base['calibration_rule'] = ('Calibrate only lambda=1: minimum failure count, then minimum worst-20%-seed final log relative gap; '
                                'within 0.05 log10 units choose lowest mean log-loss AUC.')
    base['failure_definition'] = 'A run is permanently failed if an iterate or objective becomes nonfinite, or objective gap reaches 1e15.'
    return base


def measure(losses,pairs):
    # [time, seeds]. Failures are retained as infinity in losses and counted.
    relative=losses/losses[0:1]
    logs=np.log10(np.clip(relative,1e-12,1e12))
    count=max(1,int(np.ceil(losses.shape[1]*.2)))
    tail=float(np.mean(np.sort(logs[-1])[-count:]))
    auc=float(np.mean(np.mean(logs[1:],axis=0)))
    failed=~np.isfinite(losses[-1])
    hit=relative<=1e-3
    first=np.where(hit.any(axis=0),hit.argmax(axis=0),np.inf)
    q90=float(np.quantile(losses[-1],.9,method='higher'))
    return dict(failures=int(failed.sum()),runs=losses.shape[1],median_final=float(np.median(losses[-1])),
                q90_final=q90,tail_log=tail,auc_log=auc,score=tail+.15*auc,
                median_calls_to_1e3=float(np.median(first)*2*pairs),successes_1e3=int(np.isfinite(first).sum()))


def controller_config(base,variant,case):
    c=dict(base)
    c.update({k:v for k,v in variant.items() if k not in ['id','label','method','eligible_lambda']})
    c.update(pairs=case['pairs'],steps=base['evaluation_budget']//(2*case['pairs']))
    return c


def diag(trace,losses):
    valid=(trace['distribution_update']==1)&np.isfinite(trace['lambda'])
    valid &= (losses[:-1]/losses[0:1]>1e-10)
    finite_L=valid&np.isfinite(trace['eta_sensitivity'])
    return dict(median_lambda=float(np.median(trace['lambda'][valid])),
                median_gain=float(np.median(trace['parallel_gain'][valid])),
                median_confidence=float(np.median(trace['split_confidence'][valid])),
                median_eta_L=float(np.median(trace['eta_sensitivity'][finite_L])) if finite_L.any() else float('nan'),
                fallback_fraction=float(np.mean(trace['lambda'][valid]<1.1)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='robust_results');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=Path(args.out);out.mkdir(exist_ok=True)
    for folder in ['calibration','validation','test']: (out/folder).mkdir(exist_ok=True)
    base=clean_inherited_metadata(json.loads(Path('results/config.json').read_text(encoding='utf-8')));base.pop('runtime_seconds',None)
    base.update(evaluation_budget=48000,calibration_seeds=list(range(3000,3008)),
                validation_seeds=list(range(4000,4012)),test_seeds=list(range(6000,6024)),
                lr_factors=[.5,1.,2.],candidates=candidates(),cases=cases(),
                ranking='Failures first, then mean of worst-20%-seed log-relative final gap + 0.15 mean log-loss AUC, averaged equally over tasks and LR factors. Numerical log floor -12, failure score +12.',
                fairness='All controllers use the same per-task base learning rate calibrated only for lambda=1, then multiply it by 0.5/1/2. Stress cases transfer the same base rate without retuning. All training runs use 48000 function evaluations.')
    (out/'config.json').write_text(json.dumps(base,indent=2,ensure_ascii=False),encoding='utf-8')
    variants=base['candidates'];by_id={v['id']:v for v in variants};base_cases=base['cases'][:6]
    start=time.perf_counter();calibration_rows=[];base_lrs={}
    for case in base_cases:
        problem=Problem(case['problem'],**case['kwargs']);rates=np.asarray(base['lr_multipliers'])/problem.lr_scale
        c=controller_config(base,by_id['isotropic'],case)
        calibration_path=out/'calibration'/f"{case['id']}.npz"
        if args.resume and calibration_path.exists():
            losses=np.load(calibration_path)['losses']
        else:
            losses,_=run(problem,'sigma_only',base['calibration_seeds'],rates,c)
        measures=[measure(losses[:,i,:],case['pairs']) for i in range(len(rates))]
        least_fail=min(r['failures'] for r in measures)
        valid=[i for i,r in enumerate(measures) if r['failures']==least_fail]
        best_score=min(measures[i]['tail_log'] for i in valid)
        near=[i for i in valid if measures[i]['tail_log']<=best_score+.05]
        best=min(near,key=lambda i:measures[i]['auc_log'])
        base_lrs[case['problem']]=float(rates[best])
        calibration_rows.extend(dict(problem=case['problem'],lr=float(rates[i]),selected=i==best,**r) for i,r in enumerate(measures))
        np.savez_compressed(out/'calibration'/f"{case['id']}.npz",losses=losses,rates=rates,seeds=base['calibration_seeds'])
        print('CALIBRATE',case['id'],'lr',rates[best],'boundary',best in [0,len(rates)-1],flush=True)
    write_csv(out/'calibration.csv',calibration_rows)
    (out/'base_learning_rates.json').write_text(json.dumps(base_lrs,indent=2),encoding='utf-8')
    validation=[]
    for case in base_cases:
        problem=Problem(case['problem'],**case['kwargs']);rates=np.asarray(base['lr_factors'])*base_lrs[case['problem']]
        for j,variant in enumerate(variants):
            c=controller_config(base,variant,case);path=out/'validation'/f"{case['id']}__{variant['id']}.npz"
            if args.resume and path.exists():
                data=dict(np.load(path));losses=data['losses'];trace={k:v for k,v in data.items() if k not in ['losses','rates','seeds']}
            else:
                losses,trace=run(problem,variant['method'],base['validation_seeds'],rates,c,diagnostics=True)
                np.savez_compressed(path,losses=losses,rates=rates,seeds=base['validation_seeds'],**trace)
            for i,factor in enumerate(base['lr_factors']):
                validation.append(dict(case=case['id'],id=variant['id'],lr_factor=factor,lr=float(rates[i]),
                                       eligible_lambda=variant['eligible_lambda'],**measure(losses[:,i,:],case['pairs']),
                                       **diag({k:v[:,i,:] for k,v in trace.items()},losses[:,i,:])))
            if (j+1)%4==0: print('VALIDATE',case['id'],j+1,'/',len(variants),'elapsed',round(time.perf_counter()-start),flush=True)
        write_csv(out/'validation_summary.csv',validation)
    rankings=[]
    for variant in variants:
        rows=[r for r in validation if r['id']==variant['id']]
        rankings.append(dict(id=variant['id'],eligible_lambda=variant['eligible_lambda'],failures=sum(r['failures'] for r in rows),
                             runs=sum(r['runs'] for r in rows),tail_log=float(np.mean([r['tail_log'] for r in rows])),
                             auc_log=float(np.mean([r['auc_log'] for r in rows])),score=float(np.mean([r['score'] for r in rows]))))
    ordered=sorted(rankings,key=lambda r:(r['failures'],r['score']))
    best_lambda=next(r['id'] for r in ordered if r['eligible_lambda'])
    best_all=ordered[0]['id']
    best_sensitivity=min([r for r in rankings if 'sensitivity' in r['id'] and r['eligible_lambda']],key=lambda r:(r['failures'],r['score']))['id']
    best_momentum=min([r for r in rankings if r['id'].startswith('momentum_sensitivity')],key=lambda r:(r['failures'],r['score']))['id']
    selection=dict(best_lambda_only=best_lambda,best_including_gain_normalization=best_all,best_sensitivity=best_sensitivity,best_momentum=best_momentum)
    (out/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    write_csv(out/'validation_ranking.csv',ordered)
    print('LOCKED SELECTION',json.dumps(selection),'before test seeds',flush=True)
    test_ids=list(dict.fromkeys(['isotropic','axis16',best_lambda,best_all,best_momentum,'raw_momentum_sensitivity1','sensitivity1']))
    stress_ids=list(dict.fromkeys(['isotropic','axis16',best_lambda,best_all,best_momentum]))
    base['tested_ids']=test_ids
    base['stress_tested_ids']=stress_ids
    (out/'config.json').write_text(json.dumps(base,indent=2,ensure_ascii=False),encoding='utf-8')
    tests=[]
    for case in base['cases']:
        problem=Problem(case['problem'],**case['kwargs']);rates=np.asarray(base['lr_factors'])*base_lrs[case['problem']]
        ids=(stress_ids if case['stress'] else test_ids)+(['fixed_sigma_control'] if case['problem']=='noisy_sphere' else [])
        for identifier in ids:
            variant=by_id[identifier] if identifier!='fixed_sigma_control' else dict(by_id['isotropic'],id=identifier,method='isotropic')
            c=controller_config(base,variant,case);path=out/'test'/f"{case['id']}__{identifier}.npz"
            if args.resume and path.exists():
                data=dict(np.load(path));losses=data['losses'];trace={k:v for k,v in data.items() if k not in ['losses','rates','seeds']}
            else:
                losses,trace=run(problem,variant['method'],base['test_seeds'],rates,c,diagnostics=True)
                np.savez_compressed(path,losses=losses,rates=rates,seeds=base['test_seeds'],**trace)
            for i,factor in enumerate(base['lr_factors']):
                tests.append(dict(case=case['id'],problem=case['problem'],stress=case['stress'],id=identifier,
                                  lr_factor=factor,lr=float(rates[i]),pairs=case['pairs'],steps=c['steps'],
                                  **measure(losses[:,i,:],case['pairs']),
                                  **diag({k:v[:,i,:] for k,v in trace.items()},losses[:,i,:])))
        print('TEST',case['id'],'completed','elapsed',round(time.perf_counter()-start),flush=True)
        write_csv(out/'test_summary.csv',tests)
    aggregate=[]
    for identifier in test_ids:
        for group in ['original','stress','all']:
            rows=[r for r in tests if r['id']==identifier and (group=='all' or r['stress']==(group=='stress'))]
            if not rows:
                continue
            aggregate.append(dict(id=identifier,group=group,failures=sum(r['failures'] for r in rows),runs=sum(r['runs'] for r in rows),
                                  tail_log=float(np.mean([r['tail_log'] for r in rows])),auc_log=float(np.mean([r['auc_log'] for r in rows])),
                                  score=float(np.mean([r['score'] for r in rows]))))
    write_csv(out/'test_aggregate.csv',aggregate)
    base['runtime_seconds']=time.perf_counter()-start
    (out/'config.json').write_text(json.dumps(base,indent=2,ensure_ascii=False),encoding='utf-8')
    print('COMPLETE',round(base['runtime_seconds'],1),'seconds',flush=True)


if __name__=='__main__': main()
