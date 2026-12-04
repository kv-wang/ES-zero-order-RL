"""Toy binary-verifier rewards inspired by ES LLM post-training protocols.

No LLM is used. In greedy mode, a prompt includes a fixed difficulty threshold;
every candidate uses the same sampled prompts. Stochastic mode adds independent
response randomness, deliberately extending the temperature-zero paper setup.
"""
from __future__ import annotations
import numpy as np
from adaptive_cosine_es import CosineController


class RewardToy:
    def __init__(self,geometry='quadratic',dimension=12,batch_size=64,kind='greedy',
                 initial_scale=1.,ceiling=1.,condition=30.,setup_seed=57219,fixed_prompts=False):
        self.geometry=geometry;self.d=dimension;self.n=batch_size;self.kind=kind
        self.initial_scale=initial_scale;self.ceiling=ceiling;self.types=8
        self.fixed_prompts=fixed_prompts
        rng=np.random.default_rng(setup_seed)
        self.rotation=np.linalg.qr(rng.normal(size=(dimension,dimension)))[0]
        eigen=np.geomspace(1/condition,1,dimension) if geometry=='ellipsoid' else np.ones(dimension)
        eigen=eigen/eigen.mean()
        self.weights=eigen[None,:]*rng.uniform(.5,1.5,(self.types,dimension))/dimension
        self.scales=np.geomspace(.7,1.4,self.types)

    def initial(self,seeds):
        x=np.stack([np.random.default_rng(s+100000).normal(size=self.d) for s in seeds])*self.initial_scale
        if self.geometry=='valley':return np.resize([-1.2,1.],self.d)+.1*x
        return x

    def probabilities(self,x):
        if self.geometry=='valley':
            energy=np.sum(100*(x[...,1:]-x[...,:-1]**2)**2+(1-x[...,:-1])**2,axis=-1)/(200*self.d)
            energy=energy[...,None]*self.scales
        else:
            y=x@self.rotation
            energy=.5*(y*y)@self.weights.T
        return self.ceiling*np.exp(-np.minimum(energy,700))

    def reward(self,x):return self.probabilities(x).mean(axis=-1)
    def gap(self,x):return np.maximum(self.ceiling-self.reward(x),0.)

    def evaluate(self,plus,minus,types,uniform):
        # points [rates,seeds,directions,d], types [seeds,prompts].
        result=[]
        for sign,points in enumerate([plus,minus]):
            probabilities=self.probabilities(points)
            selected=np.take_along_axis(probabilities,types[None,:,None,:],axis=-1)
            threshold=uniform[None,:,None,:] if self.kind=='greedy' else uniform[None,:,sign,:,:]
            result.append((threshold<selected).astype(float))
        return result


def cases():
    return [
        dict(id='greedy_quad64',group='greedy',kwargs=dict()),
        dict(id='greedy_ellipse64',group='greedy',kwargs=dict(geometry='ellipsoid',dimension=20)),
        dict(id='greedy_valley64',group='greedy',kwargs=dict(geometry='valley',dimension=8)),
        dict(id='greedy_sparse64',group='sparse',kwargs=dict(initial_scale=3.)),
        dict(id='greedy_quad16',group='small_batch',kwargs=dict(batch_size=16)),
        dict(id='greedy_ceiling64',group='ceiling',kwargs=dict(ceiling=.85)),
        dict(id='sampled_quad64',group='sampled',kwargs=dict(kind='sampled')),
        dict(id='sampled_ellipse64',group='sampled',kwargs=dict(kind='sampled',geometry='ellipsoid',dimension=20)),
        dict(id='greedy_fixed512',group='fixed_prompts',kwargs=dict(batch_size=512,fixed_prompts=True)),
    ]


def variants():
    def v(identifier,label,**kwargs):return dict(id=identifier,label=label,params=kwargs)
    return [
        v('iso_fixed','λ=1，固定σ',shape='isotropic',sigma_policy='fixed',refresh='periodic',interval=1),
        v('cos_fixed1','cos，固定σ，k=1',sigma_policy='fixed',refresh='periodic',interval=1),
        v('cos_fixed10','cos，固定σ，k=10/lag=10',sigma_policy='fixed',refresh='periodic',interval=10,cosine_lag=10),
        v('cos_shrink','cos，momentum收缩σ，k=1',sigma_policy='shrink',refresh='periodic',interval=1),
        v('cos_event','cos，固定σ，事件刷新',sigma_policy='fixed'),
        v('iso_trust','λ=1，奖励预算σ(τ=.1)',shape='isotropic',sigma_policy='reward_trust'),
        v('iso_trust_soft','λ=1，奖励预算σ(τ=.3)',shape='isotropic',sigma_policy='reward_trust',reward_trust=.3),
        v('cos_trust1','cos，奖励预算σ，k=1',sigma_policy='reward_trust',refresh='periodic',interval=1),
        v('cos_trust10','cos，奖励预算σ，k=10/lag=1',sigma_policy='reward_trust',refresh='periodic',interval=10),
        v('cos_trust_event','cos，奖励预算σ，事件刷新',sigma_policy='reward_trust'),
        v('cos_trust_soft','cos，奖励预算σ(τ=.3)，事件刷新',sigma_policy='reward_trust',reward_trust=.3),
        v('cos_trust_gate','cos×信噪比门控，奖励预算σ，事件刷新',sigma_policy='reward_trust',snr_gate=True),
        v('iso_activity','λ=1，保留奖励σ',shape='isotropic',sigma_policy='reward_trust',reward_basis='success',reward_trust=.3,sigma_max_ratio=16.),
        v('cos_activity_event','cos，保留奖励σ，事件刷新',sigma_policy='reward_trust',reward_basis='success',reward_trust=.3,sigma_max_ratio=16.),
        v('cos_activity10','cos，保留奖励σ，k=10/lag=10',sigma_policy='reward_trust',refresh='periodic',interval=10,cosine_lag=10,reward_basis='success',reward_trust=.3,sigma_max_ratio=16.),
        v('cos_activity_gate','cos×信噪比门控，保留奖励σ，事件刷新',sigma_policy='reward_trust',snr_gate=True,reward_basis='success',reward_trust=.3,sigma_max_ratio=16.),
        v('cos_activity_lag10','cos(lag=10)，保留奖励σ，事件刷新',sigma_policy='reward_trust',cosine_lag=10,reward_basis='success',reward_trust=.3,sigma_max_ratio=16.),
        v('cos_activity_cap4','cos(lag=10,λ≤4)，保留奖励σ，事件刷新',sigma_policy='reward_trust',cosine_lag=10,lambda_max=4.,reward_basis='success',reward_trust=.3,sigma_max_ratio=16.),
    ]


def run_reward_toy(problem,seeds,rates,config,diagnostics=False):
    B=config['pairs'];steps=config['steps'];shape=(len(rates),len(seeds))
    x=np.broadcast_to(problem.initial(seeds),shape+(problem.d,)).copy()
    state=CosineController(x,np.asarray(rates)[:,None],config['sigma0'],dict(config,reward_batch=problem.n))
    rngs=[[np.random.default_rng(np.random.SeedSequence([s,key])) for s in seeds] for key in [31,47,59]]
    directions,prompts,outcomes=rngs
    losses=np.empty((steps+1,)+shape);losses[0]=problem.gap(x)
    alive=np.ones(shape,dtype=bool)
    traces={key:[] for key in ['lambda_used','sigma_used','refresh','reliability','momentum_norm','reward','fitness_variance','paired_variance','zero_difference']}
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        for t in range(steps):
            z=np.stack([r.normal(size=(B,problem.d)) for r in directions])
            px,mx=state.ask(np.broadcast_to(z[None],shape+(B,problem.d)))
            if not problem.fixed_prompts or t==0:
                types=np.stack([r.integers(0,problem.types,size=problem.n) for r in prompts])
                usize=(problem.n,) if problem.kind=='greedy' else (2,B,problem.n)
                uniform=np.stack([r.random(usize) for r in outcomes])
            rp,rm=problem.evaluate(px,mx,types,uniform)
            feedback=None
            if state.probe:
                center=(rp[...,-1,:]+rm[...,-1,:])/2
                shift=center-np.mean((rp[...,:state.unique,:]+rm[...,:state.unique,:])/2,axis=-2)
                feedback=dict(shift_variance=np.var(shift,axis=-1,ddof=1)/problem.n)
            if diagnostics:
                reward=problem.reward(state.x)
                values=dict(state.metric,momentum_norm=np.linalg.norm(state.mhat,axis=-1),reward=reward,
                            fitness_variance=np.zeros_like(reward) if problem.fixed_prompts else reward*(1-reward)/problem.n,
                            paired_variance=np.mean(np.var(rp-rm,axis=-1,ddof=1),axis=-1)/problem.n,
                            zero_difference=np.mean(rp.mean(axis=-1)==rm.mean(axis=-1),axis=-1))
                for key in traces:traces[key].append(np.where(alive,values[key],np.nan))
            state.tell(1-rp.mean(axis=-1),1-rm.mean(axis=-1),feedback)
            value=problem.gap(state.x)
            alive&=np.isfinite(value)&np.all(np.isfinite(state.x),axis=-1)&(np.linalg.norm(state.x,axis=-1)<1e6)
            losses[t+1]=np.where(alive,value,np.inf)
            for name in ['x','m','mhat','corrected_m']:
                setattr(state,name,np.where(alive[...,None],getattr(state,name),0.))
    return losses,({k:np.stack(value) for k,value in traces.items()} if diagnostics else {})
