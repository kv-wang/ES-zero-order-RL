"""Validate a past momentum axis with NEW, covariance-corrected ES samples.

The cross-direction energy estimates are conditionally unbiased for the
Gaussian-smoothed objective. Ratios/clipping and jackknife margins are NOT
unbiased or finite-sample confidence guarantees. No true gradient is accessed.
"""
import numpy as np
from batch_ellipsoid_es import BatchEllipsoidES
from es_experiment import inverse_covariance_vector, norm


def alignment_evidence(h, axis, *, margin=.5):
    """h[..., directions, d]; unit axis[..., d], chosen before drawing h.

    Directions and their prompt batches must be independent conditional on
    past history. Signs within a direction may share prompts/randomness.
    Complexity O(directions*d), no d-by-d covariance matrix.
    margin=.5 is an exploratory null/power-calibrated heuristic, NOT a certified
    confidence level. It must be recalibrated for new noise/task families.
    """
    h=np.asarray(h,dtype=float);axis=np.asarray(axis,dtype=float)
    n,d=h.shape[-2:]
    if n<3 or d<2:raise ValueError('At least 3 independent directions and dimension >=2 required')
    total=h.sum(axis=-2);squares=(h*h).sum(axis=-1);energy=squares.sum(axis=-1)
    signal=((total*total).sum(axis=-1)-energy)/(n*(n-1))
    projections=(h*axis[...,None,:]).sum(axis=-1)
    psum=projections.sum(axis=-1);p2=(projections*projections).sum(axis=-1)
    parallel=(psum*psum-p2)/(n*(n-1))
    advantage=parallel-signal/d
    # Delete one independent direction, not one rollout (signs share a direction).
    minus=total[...,None,:]-h
    leave_s=((minus*minus).sum(axis=-1)-energy[...,None]+squares)/((n-1)*(n-2))
    leave_p=((psum[...,None]-projections)**2-p2[...,None]+projections**2)/((n-1)*(n-2))
    def jackknife(values):
        return np.sqrt((n-1)/n*np.sum((values-values.mean(axis=-1,keepdims=True))**2,axis=-1))
    se_s=jackknife(leave_s);se_p=jackknife(leave_p);se_a=jackknife(leave_p-leave_s/d)
    signed=psum/n;se_signed=np.sqrt(np.sum((projections-signed[...,None])**2,axis=-1)/(n*(n-1)))
    signal_lower=signal-margin*se_s;signal_upper=signal+margin*se_s
    parallel_lower=parallel-margin*se_p;advantage_lower=advantage-margin*se_a
    eps=1e-30
    identifiable=(signal_lower>eps)&(advantage_lower>0)&(norm(axis)>.5)
    q_point=np.clip(parallel/np.maximum(signal,eps),0,1)
    q_lower=np.where(identifiable,np.clip(parallel_lower/np.maximum(signal_upper,eps),0,1),0.)
    quality=np.clip((q_lower-1/d)/(1-1/d),0,1)
    return dict(signal=signal,parallel_signal=parallel,advantage=advantage,
        se_signal=se_s,se_parallel=se_p,se_advantage=se_a,
        signal_lower=signal_lower,advantage_lower=advantage_lower,
        q_point=q_point,q_lower=q_lower,quality=quality,
        signed_projection=signed,se_signed_projection=se_signed,
        opposed=(signed+margin*se_signed<0),identifiable=identifiable)


class ValidatedEllipsoidES(BatchEllipsoidES):
    """Conservative prototype; fresh-batch validation, no EMA-cosine decisions.

    A candidate axis is chosen from the momentum BEFORE the current batch;
    only that tested axis can receive its resulting lambda on the NEXT step.
    Every step can shrink lambda. Increases/reorientation occur every
    shape_interval steps. No evidence is pooled across changing axes/iterates.
    This avoids a second double use of the data, at the price of noisy decisions
    and one-step drift. The default is intentionally conservative.
    """
    def __init__(self,x0,rates,sigma,*,lambda_max=4.,margin=.5,shape_interval=4,
                 reset_opposed=False,sign_margin=2.,**config):
        if shape_interval<1 or lambda_max<1:raise ValueError('Invalid shape controls')
        if config.get('radius','fixed')!='fixed':raise ValueError('Prototype uses fixed sigma')
        config.setdefault('pairs',32)
        config.update(shape='isotropic',radius='fixed',lambda_max=lambda_max)
        super().__init__(x0,rates,sigma,**config)
        if self.d<2:raise ValueError('Prototype requires dimension >=2')
        self.margin=margin;self.shape_interval=shape_interval;self.reset_opposed=reset_opposed;self.sign_margin=sign_margin
        self.mass=np.zeros(self.shape);self.evidence={}

    def ask(self,z):
        c=self.c;B=c['pairs']
        if z.shape!=self.shape+(B,self.d):raise ValueError('Incorrect directions shape')
        # Freeze all candidate axes before observing this batch.
        self.old_m_axis=self.m/np.maximum(norm(self.m)[...,None],1e-30)
        self.reorient=self.t+1>=c['warmup'] and (self.t+1-c['warmup'])%self.shape_interval==0
        self.candidate=self.old_m_axis.copy() if self.reorient else self.axis.copy()
        self.a=self.d/(self.d-1+self.lam)
        projection=np.sum(z*self.axis[...,None,:],axis=-1)
        self.eps=np.sqrt(self.a)[...,None,None]*(z+(np.sqrt(self.lam)-1)[...,None,None]*projection[...,None]*self.axis[...,None,:])
        self.used_sigma=self.sigma.copy();self.audit=False;self.B=B
        self.diagnostic_axis=self.candidate.copy()
        self.metrics=dict(lam=self.lam.copy(),sigma=self.sigma.copy())
        return self.x[...,None,:]+self.sigma[...,None,None]*self.eps,self.x[...,None,:]-self.sigma[...,None,None]*self.eps

    def tell(self,rplus,rminus):
        B=self.c['pairs'];expected=self.shape+(B,self.c['prompts'])
        if rplus.shape!=expected or rminus.shape!=expected:raise ValueError('Incorrect reward matrix')
        diff=(rminus.mean(axis=-1)-rplus.mean(axis=-1))/(2*self.used_sigma[...,None])
        raw=diff[...,None]*self.eps
        h=inverse_covariance_vector(raw,self.axis[...,None,:],self.a[...,None],self.lam[...,None])
        evidence=alignment_evidence(h,self.candidate,margin=self.margin)
        momentum_check=alignment_evidence(h,self.old_m_axis,margin=self.sign_margin)
        target=1+(self.c['lambda_max']-1)*evidence['quality']
        if self.reorient:
            # Same tested axis receives this evidence. Old lambda is only a rate
            # limit: fresh evidence bounds the new target; no old q is reused.
            next_axis=self.candidate.copy()
            next_lambda=np.where(target>self.lam,np.sqrt(self.lam*target),target)
        else:
            next_axis=self.axis.copy();next_lambda=np.minimum(self.lam,target)
        reset=momentum_check['opposed'] if self.reset_opposed else np.zeros(self.shape,dtype=bool)
        old_x=self.x.copy();old_m=self.m.copy();old_cm=self.cm.copy()
        # Parent bookkeeping retains diagnostic summaries and exact cost counting.
        super().tell(rplus,rminus)
        beta=np.where(reset,0.,self.c['beta'])
        self.mass=beta*self.mass+(1-beta)
        self.m=beta[...,None]*old_m+(1-beta[...,None])*raw.mean(axis=-2)
        self.cm=beta[...,None]*old_cm+(1-beta[...,None])*h.mean(axis=-2)
        self.x=old_x-self.lr[...,None]*self.m/np.maximum(self.mass[...,None],1e-30)
        self.axis=next_axis;self.lam=next_lambda
        self.evidence=evidence
        self.metrics.update({k:np.asarray(v).copy() for k,v in evidence.items()})
        self.metrics.update(next_lambda=next_lambda.copy(),momentum_reset=reset.copy())


def maximize_validated_reward(evaluate,x0,*,learning_rate,sigma,pairs=32,prompts=4,budget=32768,seed=0,**config):
    """Same callback and rollout accounting as maximize_reward_batch."""
    x=np.asarray(x0,dtype=float)
    if x.ndim!=1:raise ValueError('x0 must be one vector')
    state=ValidatedEllipsoidES(x,learning_rate,sigma,pairs=pairs,prompts=prompts,**config)
    streams=np.random.SeedSequence(seed).spawn(2);direction_rng,outcome_rng=[np.random.default_rng(s) for s in streams]
    cost=2*pairs*prompts;trace=[]
    for t in range(budget//cost):
        plus,minus=state.ask(direction_rng.normal(size=(pairs,len(x))))
        ids=np.arange(pairs*prompts).reshape(pairs,prompts)
        rewards=np.asarray(evaluate(np.concatenate([plus,minus]),np.concatenate([ids,ids]),outcome_rng),dtype=float)
        if rewards.shape!=(2*pairs,prompts) or not np.isfinite(rewards).all() or np.any((rewards<0)|(rewards>1)):
            raise ValueError('Return one finite [0,1] reward per answer')
        state.tell(rewards[:pairs],rewards[pairs:])
        if t%16==0 or t==budget//cost-1:trace.append(dict(round=t+1,rollouts=state.rollouts,**{k:float(v) for k,v in state.metrics.items()}))
        if not np.isfinite(state.x).all():return dict(x=state.x,status='nonfinite_update',rollouts=state.rollouts,trace=trace)
    return dict(x=state.x,status='budget_exhausted',rollouts=state.rollouts,unspent=budget-state.rollouts,trace=trace)
