"""Meaningful invariants: baseline equality, axes, covariance, budgets, prefixes."""
from pathlib import Path
import hashlib,json
import numpy as np
from relaxed_alignment_es import RelaxedEllipsoidES,maximize_relaxed_reward
from batch_ellipsoid_es import BatchEllipsoidES
from study_relaxed_optimizer import run,PRIMARY
from study_validated_optimizer import run as prior_run
from rl_reward_toys import RewardToy

rng=np.random.default_rng(116091);toy=RewardToy(kind='sampled');seeds=[101000,101001]
reg=dict(id='check',pairs=8,prompts=4,budget=64*40)
for method in ['iso','cos4','fresh4','validated4']:
    new,*_=run(toy,seeds,[.125,.5],[.3,1.],reg,method,.9,True)
    old,*_=prior_run(toy,seeds,[.125,.5],[.3,1.],reg,method,.9,True)
    np.testing.assert_array_equal(new,old)
for method in PRIMARY+['guard_no_veto']:
    full,_,trace,_=run(toy,seeds,[.25],[1.],reg,method,.9,True)
    short,*_=run(toy,seeds,[.25],[1.],dict(reg,budget=64*20),method,.9)
    np.testing.assert_array_equal(short,full[:21]);assert np.all((trace['lambda']>=1)&(trace['lambda']<=4))

for mode in ['hold','window','guard']:
    a=RelaxedEllipsoidES(np.ones(12),.2,1.,mode=mode,lambda_max=1.,pairs=8,prompts=4)
    b=BatchEllipsoidES(np.ones(12),.2,1.,pairs=8,prompts=4)
    previous=None
    for t in range(40):
        z=rng.normal(size=(8,12));pa=a.ask(z);pb=b.ask(z)
        np.testing.assert_allclose(pa,pb,rtol=1e-14,atol=1e-14)
        candidate=a.candidate.copy()
        if mode=='window' and a.pool_count>0:np.testing.assert_array_equal(candidate,previous)
        previous=candidate.copy();rewards=[rng.integers(2,size=(8,4)).astype(float) for _ in range(2)]
        a.tell(*rewards);b.tell(*rewards);np.testing.assert_allclose(a.x,b.x,rtol=1e-14,atol=1e-14)
        if a.metrics['shape_event']:np.testing.assert_array_equal(a.axis,candidate)
        assert a.lam==1
    assert a.rollouts==b.rollouts==40*64
    for D,N in [(4,1),(8,4),(32,4)]:
        seen=[]
        def evaluate(points,ids,rng):
            assert points.shape==(2*D,12) and ids.shape==(2*D,N)
            np.testing.assert_array_equal(ids[:D],ids[D:]);seen.append(2*D*N)
            p=np.exp(-np.sum(points*points,axis=-1)/24)
            return (rng.random((2*D,N))<p[:,None]).astype(float)
        result=maximize_relaxed_reward(evaluate,np.ones(12),learning_rate=.1,sigma=1.,pairs=D,prompts=N,budget=3*(2*D*N)+3,mode=mode)
        assert result['rollouts']==sum(seen)==3*(2*D*N) and result['unspent']==3

out=dict(status='PASS',unchanged_control_runner_exact=True,all_method_prefixes_exact=True,
    tested_axis_timing=True,fixed_window_axis=True,lambda_one_matches_isotropic=True,
    rollout_budgets_checked=[8,64,256],source_sha256=hashlib.sha256(Path('relaxed_alignment_es.py').read_bytes()).hexdigest())
root=Path('batch_ellipsoid_results/relaxed_optimizer');root.mkdir(parents=True,exist_ok=True)
(root/'checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
