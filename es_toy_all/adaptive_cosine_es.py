"""Cosine-guided ES with event-triggered covariance refresh and measured radius.

The optimizer consumes only function values. A radius audit uses repetitions and
two radii within the usual 2*B evaluations, reducing unique directions that step.
The radius rule is a local stationary-momentum MSE proxy, not an optimum theorem.
"""
from __future__ import annotations
import numpy as np
from es_experiment import norm, make_random_streams, inverse_covariance_vector


DEFAULTS = dict(beta=.9, warmup=20, pairs=16, lambda_max=16., shape='cosine',
                refresh='event', interval=10, cosine_lag=1, axis_tolerance=.05,
                lambda_tolerance=.25, sigma_policy='measured', sigma_interval=20,
                sigma_min_ratio=1e-4, sigma_max_ratio=8., radius_alpha=.2,
                radius_change=1.5, snr_gate=False, reward_trust=.1,
                reward_batch=64, reward_margin=1., reward_basis='error')


def radius_statistics(plus, minus, eps, sigma, unique, pilot):
    """Independent repeats at r, plus the same directions at 2r.

    With independent additive observation variance nu:
      H = (D_2r - mean(D_r^a,D_r^b))*eps/3
    estimates the r^2 leading smoothing-bias contribution, with noise covariance
    nu*eps*eps.T/(24*r^2). Off-diagonal products remove this measurement variance.
    """
    p=pilot; r=sigma[...,None]
    pa,ma=plus[...,:p],minus[...,:p]
    pb,mb=plus[...,unique:unique+p],minus[...,unique:unique+p]
    pl,ml=plus[...,unique+p:unique+2*p],minus[...,unique+p:unique+2*p]
    nu=np.mean((pa-pb)**2+(ma-mb)**2,axis=-1)/4
    small=(pa-ma+pb-mb)/(4*r)
    large=(pl-ml)/(4*r)
    H=((large-small)/3)[...,None]*eps[...,:p,:]
    energy=np.sum(H*H,axis=(-2,-1))
    Q=(np.sum(H.sum(axis=-2)**2,axis=-1)-energy)/(p*(p-1))
    T=energy/p-nu/(24*sigma**2)*np.mean(np.sum(eps[...,:p,:]**2,axis=-1),axis=-1)
    return nu,Q/sigma**4,T/sigma**4


class CosineController:
    """Batched ask/tell state; no objective, exact gradient, or known noise input."""
    def __init__(self,x0,rates,sigma,config=None):
        self.c=dict(DEFAULTS);self.c.update(config or {})
        self.x=np.asarray(x0,dtype=float).copy();self.d=self.x.shape[-1]
        self.shape=self.x.shape[:-1];self.rate=np.broadcast_to(np.asarray(rates),self.shape)
        self.sigma0=float(sigma);self.sigma=np.full(self.shape,sigma)
        c=self.c
        if (self.d<2 or c['pairs']<8 or c['pairs']%4 or sigma<=0 or
            np.any(self.rate<=0) or not 0<=c['beta']<1 or c['warmup']<1 or
            c['interval']<1 or c['cosine_lag']<1 or c['sigma_interval']<1):
            raise ValueError('Require d>=2, B a multiple of four >=8, and valid positive settings')
        self.m=np.zeros_like(self.x);self.mhat=self.m.copy();self.axis=self.m.copy()
        self.previous_m=[];self.lam=np.ones(self.shape);self.reference=np.zeros(self.shape)
        self.age=np.zeros(self.shape,dtype=int);self.t=0
        self.q=self.t2=self.nu=None
        self.reward_curve=None;self.reward_curve_var=None
        self.corrected_m=np.zeros_like(self.x);self.m_noise=np.zeros(self.shape)
        self.probe=False;self.metric={};self.refresh_count=np.zeros(self.shape)

    def ask(self,z):
        c=self.c;t=self.t;B=c['pairs'];mn=norm(self.m)
        current=self.m/np.maximum(mn[...,None],1e-30)
        lag=c['cosine_lag']
        old=self.previous_m[-lag] if len(self.previous_m)>=lag else np.zeros_like(self.m)
        denom=mn*norm(old)
        cosine=np.where(denom>1e-24,np.sum(self.m*old,axis=-1)/np.maximum(denom,1e-30),0.)
        cosine=np.clip(cosine,-1,1)
        target=np.ones(self.shape) if c['shape']=='isotropic' else 1+(c['lambda_max']-1)*np.maximum(cosine,0)**2
        energy=np.sum(self.corrected_m**2,axis=-1)
        reliability=np.clip(1-self.m_noise/np.maximum(energy,1e-30),0,1)
        if c['snr_gate']:target=1+(target-1)*reliability
        axis_cos=np.sum(current*self.axis,axis=-1)
        drift=1-np.clip(axis_cos,-1,1)**2
        if c['refresh']=='event':
            refresh=(t>=c['warmup'])&((t==c['warmup'])|(self.age>=c['interval'])|
                (drift>c['axis_tolerance'])|(np.abs(np.log(target/np.maximum(self.lam,1e-30)))>c['lambda_tolerance']))
        else:refresh=np.full(self.shape,t>=c['warmup'] and (t-c['warmup'])%c['interval']==0)
        self.axis=np.where(refresh[...,None],current,self.axis)
        self.lam=np.where(refresh,target,self.lam)
        self.lam=np.where(mn>1e-30,self.lam,1.)
        self.refresh_count+=refresh
        age_used=self.age.copy();self.age=np.where(refresh,0,self.age)
        if c['sigma_policy']=='shrink':
            ratio=norm(self.mhat)/np.maximum(self.reference/c['warmup'],1e-30)
            sig=self.sigma0*np.sqrt(np.clip(ratio,.05**2,1))
            self.sigma=np.where(refresh,sig,self.sigma)
        elif c['sigma_policy']=='cosine':
            sig=self.sigma0*np.sqrt(.05**2+(1-.05**2)*np.maximum(cosine,0)**2)
            self.sigma=np.where(refresh,sig,self.sigma)
        self.a=self.d/(self.d-1+self.lam)
        projection=np.sum(z*self.axis[...,None,:],axis=-1)
        self.eps=np.sqrt(self.a)[...,None,None]*(z+(np.sqrt(self.lam)-1)[...,None,None]*projection[...,None]*self.axis[...,None,:])
        self.probe=c['sigma_policy'] in ['measured','reward_trust'] and t>=c['warmup'] and (t-c['warmup'])%c['sigma_interval']==0
        self.unique=B;self.pilot=B//4
        if self.probe and c['sigma_policy']=='reward_trust':
            self.unique=B-1
            offsets=np.concatenate([self.eps[...,:self.unique,:],np.zeros_like(self.eps[...,:1,:])],axis=-2)
        elif self.probe:
            self.unique=B-2*self.pilot
            offsets=np.concatenate([self.eps[...,:self.unique,:],self.eps[...,:self.pilot,:],2*self.eps[...,:self.pilot,:]],axis=-2)
        else:offsets=self.eps
        offsets=self.sigma[...,None,None]*offsets
        self.metric=dict(lambda_used=self.lam.copy(),sigma_used=self.sigma.copy(),cosine=cosine,
                         refresh=refresh.astype(float),interval=np.where(refresh,age_used,np.nan),
                         reliability=reliability,probe=np.full(self.shape,float(self.probe)))
        return self.x[...,None,:]+offsets,self.x[...,None,:]-offsets

    def tell(self,plus,minus,radius_feedback=None):
        c=self.c;beta=c['beta'];B=c['pairs'];r=self.sigma.copy()
        differences=(plus[...,:self.unique]-minus[...,:self.unique])/(2*r[...,None])
        if self.probe and c['sigma_policy']=='reward_trust':
            center=(plus[...,-1]+minus[...,-1])/2
            shift=np.mean((plus[...,:self.unique]+minus[...,:self.unique])/2,axis=-1)-center
            if radius_feedback is None:
                raise ValueError('reward_trust requires per-prompt paired radius_feedback')
            curve=shift/r**2;var=radius_feedback['shift_variance']/r**4
            alpha=1. if self.reward_curve is None else c['radius_alpha']
            self.reward_curve=curve if self.reward_curve is None else (1-alpha)*self.reward_curve+alpha*curve
            self.reward_curve_var=var if self.reward_curve_var is None else (1-alpha)**2*self.reward_curve_var+alpha**2*var
            reference=center if c['reward_basis']=='error' else 1-center
            allowance=c['reward_trust']*np.maximum(reference,.5/c['reward_batch'])
            mean_shift=self.reward_curve*r**2
            margin=c['reward_margin']*np.sqrt(np.maximum(self.reward_curve_var,0))*r**2
            decrease=mean_shift-margin>allowance
            increase=mean_shift+margin<.5*allowance
            desired=np.sqrt(allowance/np.maximum(self.reward_curve,1e-30))
            desired=np.where(increase|decrease,desired,r)
            desired=np.clip(desired,self.sigma0*c['sigma_min_ratio'],self.sigma0*c['sigma_max_ratio'])
            self.sigma=r*np.clip(desired/r,1/c['radius_change'],c['radius_change'])
        elif self.probe:
            p=self.pilot;U=self.unique
            repeated=(plus[...,U:U+p]-minus[...,U:U+p])/(2*r[...,None])
            differences[...,:p]=(differences[...,:p]+repeated)/2
            nu,q,t2=radius_statistics(plus,minus,self.eps,r,U,p)
            alpha=1. if self.nu is None else c['radius_alpha']
            self.nu=nu if self.nu is None else (1-alpha)*self.nu+alpha*nu
            self.q=q if self.q is None else (1-alpha)*self.q+alpha*q
            self.t2=t2 if self.t2 is None else (1-alpha)*self.t2+alpha*t2
            # Frozen-gradient EMA measurement variance; this is only a local proxy.
            memory=(1-beta)/(1+beta)
            bias=np.maximum((1-memory/B)*self.q+memory/B*self.t2,0.)
            noise=memory*self.d*self.nu/(2*B)
            desired=np.where(bias>1e-60,(noise/np.maximum(2*bias,1e-60))**(1/6),
                             np.where(noise>1e-60,self.sigma0*c['sigma_max_ratio'],r))
            desired=np.clip(desired,self.sigma0*c['sigma_min_ratio'],self.sigma0*c['sigma_max_ratio'])
            self.sigma=r*np.clip(desired/r,1/c['radius_change'],c['radius_change'])
        contributions=differences[...,None]*self.eps[...,:self.unique,:]
        g=contributions.mean(axis=-2)
        # Interleaved halves have matching repetition patterns during audits.
        ga=contributions[...,::2,:].mean(axis=-2);gb=contributions[...,1::2,:].mean(axis=-2)
        ga=inverse_covariance_vector(ga,self.axis,self.a,self.lam)
        gb=inverse_covariance_vector(gb,self.axis,self.a,self.lam)
        self.corrected_m=beta*self.corrected_m+(1-beta)*(ga+gb)/2
        self.m_noise=beta**2*self.m_noise+(1-beta)**2*np.sum((ga-gb)**2,axis=-1)/4
        self.previous_m.append(self.m.copy())
        self.previous_m=self.previous_m[-c['cosine_lag']:]
        self.m=beta*self.m+(1-beta)*g
        self.mhat=self.m/(1-beta**(self.t+1))
        if self.t<c['warmup']:self.reference+=norm(self.mhat)
        self.x=self.x-self.rate[...,None]*self.mhat
        self.age+=1;self.t+=1


def run_adaptive_cosine(problem,seeds,rates,config,diagnostics=False):
    shape=(len(rates),len(seeds));d=problem.d
    initial=np.broadcast_to(problem.initial(seeds),shape+(d,)).copy()
    state=CosineController(initial,np.asarray(rates)[:,None],config['sigma0'],config)
    directions,data_rngs,noise_rngs=make_random_streams(problem,seeds)
    steps=config['steps'];B=config['pairs'];alive=np.ones(shape,dtype=bool)
    losses=np.empty((steps+1,)+shape);losses[0]=problem.gap(state.x)
    traces={k:[] for k in ['lambda_used','sigma_used','cosine','refresh','interval','reliability','probe']}
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        for t in range(steps):
            z=np.stack([rng.normal(size=(B,d)) for rng in directions])
            plus_x,minus_x=state.ask(np.broadcast_to(z[None],shape+(B,d)))
            batch=None
            if problem.data_batch is not None:
                idx=np.stack([rng.integers(0,len(problem.y),size=problem.data_batch) for rng in data_rngs])
                ab,yb=problem.A[idx],problem.y[idx]
                batch=(np.einsum('sbi,sbj->sij',ab,ab)/problem.data_batch,
                       np.einsum('sbi,sb->si',ab,yb)/problem.data_batch,.5*np.mean(yb**2,axis=-1))
            plus=problem.oracle(plus_x,batch);minus=problem.oracle(minus_x,batch)
            if problem.noise:
                noise=np.stack([rng.normal(size=(2,B)) for rng in noise_rngs])
                plus+=problem.noise*noise[None,:,0,:];minus+=problem.noise*noise[None,:,1,:]
            if diagnostics:
                for k in traces:traces[k].append(np.where(alive,state.metric[k],np.nan))
            state.tell(plus,minus)
            value=problem.gap(state.x)
            alive&=np.isfinite(value)&(value<1e15)&np.all(np.isfinite(state.x),axis=-1)
            losses[t+1]=np.where(alive,value,np.inf)
            for name in ['x','m','mhat','corrected_m']:
                setattr(state,name,np.where(alive[...,None],getattr(state,name),0.))
    return losses,({k:np.stack(v) for k,v in traces.items()} if diagnostics else {})


def minimize_adaptive_cosine(objective,x0,*,learning_rate,sigma,budget=32000,pairs=16,seed=0,**config):
    """Scalar callable interface. Independent noise on repeats is required.

    Each call is counted, including radius audits. The final iterate is returned.
    For a controlled data minibatch, use CosineController.ask/tell instead and
    evaluate all points of a step on the same data batch.
    """
    x=np.asarray(x0,dtype=float)
    if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('x0 must be a finite vector')
    state=CosineController(x,learning_rate,sigma,dict(config,pairs=pairs))
    rng=np.random.default_rng(np.random.SeedSequence([seed,31]));calls=0;trace=[]
    status='budget_exhausted'
    for t in range(budget//(2*pairs)):
        px,mx=state.ask(rng.normal(size=(pairs,len(x))))
        values=[]
        for points in [px,mx]:
            vals=[]
            for point in points:
                value=float(objective(point));calls+=1
                if not np.isfinite(value):
                    return dict(x=state.x,fun_evals=calls,steps=state.t,status='nonfinite_objective',trace=trace)
                vals.append(value)
            values.append(np.asarray(vals))
        state.tell(*values)
        if not np.isfinite(state.x).all():status='nonfinite_update';break
        if state.probe or t==0 or t==budget//(2*pairs)-1:
            trace.append(dict(step=t+1,fun_evals=calls,**{k:float(v) for k,v in state.metric.items()}))
    return dict(x=state.x,fun_evals=calls,steps=state.t,status=status,trace=trace)
