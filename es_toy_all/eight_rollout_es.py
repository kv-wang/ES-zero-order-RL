"""ES with exactly eight scalar reward observations per sampling/update round.

Normal round: four antithetic pairs, one prompt per pair.
Radius-audit round: three antithetic pairs plus two center evaluations on the
first two prompts. All eight rewards are counted; no hidden evaluation batch.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from es_experiment import norm,inverse_covariance_vector


DEFAULTS=dict(beta=.98,warmup=64,directions=4,lambda_mode='blocks',lambda_max=2.,
              cosine_lag=35,direction_block=32,shape_min_hold=4,shape_max_hold=32,
              axis_tolerance=.05,lambda_tolerance=.25,lambda_rise=.5,
              sigma_policy='blocked',audit_interval=8,sigma_samples=32,
              sigma_change=1.25,sigma_min_ratio=.001,sigma_max_ratio=16.,
              reward_allowance=.3,uncertainty_floor=True,sparse_exploration=True)


class EightRolloutES:
    """Vectorized ask/tell. Each ask returns eight points and eight prompt IDs."""
    def __init__(self,x0,learning_rate,sigma=.1,**config):
        self.c=dict(DEFAULTS);self.c.update(config)
        self.x=np.asarray(x0,dtype=float).copy();self.shape=self.x.shape[:-1];self.d=self.x.shape[-1]
        self.lr=np.broadcast_to(np.asarray(learning_rate,dtype=float),self.shape)
        c=self.c
        if (self.d<2 or not np.isfinite(self.x).all() or sigma<=0 or np.any(self.lr<=0) or
            c['directions'] not in [1,2,4] or not 0<=c['beta']<1 or c['warmup']<1 or
            c['cosine_lag']<1 or c['direction_block']<2 or c['audit_interval']<1 or
            c['sigma_samples']<2 or c['sigma_samples']%2 or c['shape_min_hold']<1 or
            c['shape_max_hold']<c['shape_min_hold'] or c['sigma_change']<=1):
            raise ValueError('Invalid ES configuration')
        if c['sigma_policy']!='fixed' and c['directions']!=4:
            raise ValueError('Adaptive radius uses the four-direction allocation')
        if c['lambda_mode'] not in ['isotropic','momentum','debiased','blocks']:
            raise ValueError('Unknown lambda mode')
        if c['sigma_policy'] not in ['fixed','blocked']:
            raise ValueError('Unknown radius policy')
        self.sigma0=float(sigma);self.sigma=np.full(self.shape,sigma)
        self.m=np.zeros_like(self.x);self.corrected_m=self.m.copy();self.axis=self.m.copy()
        self.history=deque(maxlen=c['cosine_lag']);self.corrected_history=deque(maxlen=c['cosine_lag'])
        self.lam=np.ones(self.shape);self.planned=np.ones(self.shape)
        self.age=np.zeros(self.shape,dtype=int);self.t=0;self.rollouts=0
        self.block_sum=np.zeros_like(self.x);self.block_n=0;self.previous_block=None
        self.block_quality=np.zeros(self.shape)
        self.radius_n=0;self.radius_shift=np.zeros(self.shape);self.radius_shift2=np.zeros(self.shape)
        self.radius_center=np.zeros(self.shape);self.radius_mutant=np.zeros(self.shape)
        self.metric={};self.audit=False

    @staticmethod
    def cosine(a,b):
        return np.clip(np.sum(a*b,axis=-1)/np.maximum(norm(a)*norm(b),1e-30),-1,1)

    def ask(self,z):
        c=self.c;t=self.t
        z=np.asarray(z)
        if z.shape!=self.shape+(4,self.d):raise ValueError('Supply four standard normal directions')
        current=self.m/np.maximum(norm(self.m)[...,None],1e-30)
        mode=c['lambda_mode'];cosine=np.zeros(self.shape)
        if mode=='isotropic':target=np.ones(self.shape)
        elif mode=='blocks':target=self.planned.copy()
        else:
            use_corrected=mode=='debiased'
            history=self.corrected_history if use_corrected else self.history
            now=self.corrected_m if use_corrected else self.m
            old=history[0] if len(history)==c['cosine_lag'] else np.zeros_like(now)
            cosine=self.cosine(now,old)
            if use_corrected:
                baseline=c['beta']**c['cosine_lag']
                quality=np.clip((cosine-baseline)/(1-baseline),0,1)**2
            else:quality=np.maximum(cosine,0)**2
            target=1+(c['lambda_max']-1)*quality
        target=np.where(norm(self.m)>1e-25,target,1.)
        drift=1-self.cosine(current,self.axis)**2
        changed=(drift>c['axis_tolerance'])|(np.abs(np.log(target/self.lam))>c['lambda_tolerance'])
        refresh=(t>=c['warmup'])&((t==c['warmup'])|(self.age>=c['shape_max_hold'])|
                                      ((self.age>=c['shape_min_hold'])&changed))
        risen=np.exp((1-c['lambda_rise'])*np.log(self.lam)+c['lambda_rise']*np.log(target))
        new_lam=np.where(target>self.lam,risen,target)
        self.lam=np.where(refresh,new_lam,self.lam)
        self.axis=np.where(refresh[...,None],current,self.axis)
        self.age=np.where(refresh,0,self.age)
        self.a=self.d/(self.d-1+self.lam)
        projection=np.sum(z*self.axis[...,None,:],axis=-1)
        eps=np.sqrt(self.a)[...,None,None]*(z+(np.sqrt(self.lam)-1)[...,None,None]*projection[...,None]*self.axis[...,None,:])
        self.audit=c['sigma_policy']=='blocked' and t>=c['warmup'] and (t-c['warmup'])%c['audit_interval']==0
        self.used_sigma=self.sigma.copy()
        if self.audit:
            self.eps=eps[...,:3,:];self.pairs=3
            offsets=np.concatenate([self.eps,-self.eps,np.zeros_like(eps[...,:2,:])],axis=-2)
            contexts=np.array([0,1,2,0,1,2,0,1])
        else:
            # Four independent prompt pairs; D=1/2/4 controls direction reuse.
            index=np.repeat(np.arange(c['directions']),4//c['directions'])
            self.eps=eps[...,index,:];self.pairs=4
            offsets=np.concatenate([self.eps,-self.eps],axis=-2)
            contexts=np.array([0,1,2,3,0,1,2,3])
        self.metric=dict(lambda_used=self.lam.copy(),sigma_used=self.sigma.copy(),refresh=refresh.astype(float),
                         audit=np.full(self.shape,float(self.audit)),cosine=cosine,block_quality=self.block_quality.copy(),
                         momentum_norm=norm(self.m)/max(1-c['beta']**max(t,1),1e-30))
        return self.x[...,None,:]+self.sigma[...,None,None]*offsets,contexts

    def tell(self,rewards):
        c=self.c;r=np.asarray(rewards,dtype=float);B=self.pairs
        if r.shape!=self.shape+(8,) or not np.isfinite(r).all() or np.any((r<0)|(r>1)):
            raise ValueError('Exactly eight finite scalar rewards in [0,1] are required')
        # Minimize negative reward. The radius in the denominator was fixed at ask.
        difference=(r[...,B:2*B]-r[...,:B])/(2*self.used_sigma[...,None])
        contributions=difference[...,None]*self.eps
        gradient=contributions.mean(axis=-2)
        corrected=inverse_covariance_vector(gradient,self.axis,self.a,self.lam)
        if self.audit:
            centers=r[...,6:8];mutants=(r[...,:2]+r[...,3:5])/2
            shift=centers-mutants
            self.radius_n+=2;self.radius_shift+=shift.sum(axis=-1);self.radius_shift2+=(shift**2).sum(axis=-1)
            self.radius_center+=centers.sum(axis=-1);self.radius_mutant+=2*mutants.sum(axis=-1)
            if self.radius_n>=c['sigma_samples']:
                n=self.radius_n;mean=self.radius_shift/n
                variance=np.maximum((self.radius_shift2-n*mean**2)/max(n-1,1),0)
                if c['uncertainty_floor']:variance=np.maximum(variance,.25/n)
                se=np.sqrt(variance/n)
                center=(self.radius_center+.5)/(n+1)
                allowance=c['reward_allowance']*center
                decrease=mean-se>allowance;increase=mean+se<.5*allowance
                desired=self.used_sigma*np.sqrt(allowance/np.maximum(mean,1e-30))
                desired=np.where(decrease|increase,desired,self.used_sigma)
                # Deliberate exploration on an all-zero block; no statistical
                # claim that a larger radius must help is made here.
                empty=(self.radius_center==0)&(self.radius_mutant==0)
                if c['sparse_exploration']:
                    desired=np.where(empty,self.used_sigma*c['sigma_change'],desired)
                ratio=np.clip(desired/self.used_sigma,1/c['sigma_change'],c['sigma_change'])
                self.sigma=np.clip(self.used_sigma*ratio,self.sigma0*c['sigma_min_ratio'],self.sigma0*c['sigma_max_ratio'])
                self.radius_n=0
                for name in ['radius_shift','radius_shift2','radius_center','radius_mutant']:getattr(self,name).fill(0)
        self.block_sum+=corrected;self.block_n+=1
        if self.block_n==c['direction_block']:
            block=self.block_sum/self.block_n
            if self.previous_block is not None:
                cross=2*np.sum(block*self.previous_block,axis=-1)
                energy=np.sum(block**2+self.previous_block**2,axis=-1)
                agreement=np.clip(cross/np.maximum(energy,1e-30),0,1)
                self.block_quality=agreement**2
                self.planned=1+(c['lambda_max']-1)*self.block_quality
            self.previous_block=block.copy();self.block_sum.fill(0);self.block_n=0
        self.history.append(self.m.copy());self.corrected_history.append(self.corrected_m.copy())
        beta=c['beta'];self.m=beta*self.m+(1-beta)*gradient
        self.corrected_m=beta*self.corrected_m+(1-beta)*corrected
        self.x-=self.lr[...,None]*self.m/(1-beta**(self.t+1))
        self.age+=1;self.t+=1;self.rollouts+=8


def maximize_reward_eight(evaluate_eight,x0,*,learning_rate,sigma=.1,rounds=4000,seed=0,**config):
    """Callback(points[8,d], prompt_ids[8], rng) -> rewards[8].

    One returned value must represent ONE generated answer, not an unreported
    average. Equal prompt_ids mean the same prompt within this round. For greedy
    evaluation, repeated identical parameter/prompt inputs are deterministic.
    Each completed round makes one parameter update and spends exactly 8 rollouts.
    """
    x=np.asarray(x0,dtype=float)
    if x.ndim!=1:raise ValueError('x0 must be one vector')
    state=EightRolloutES(x,learning_rate,sigma,**config)
    streams=np.random.SeedSequence(seed).spawn(2)
    directions,outcomes=[np.random.default_rng(s) for s in streams]
    trace=[]
    for t in range(rounds):
        points,contexts=state.ask(directions.normal(size=(4,len(x))))
        reward=evaluate_eight(points,contexts,outcomes)
        state.tell(reward)
        if state.audit or t==rounds-1:
            trace.append(dict(round=t+1,rollouts=state.rollouts,**{k:float(v) for k,v in state.metric.items()}))
        if not np.isfinite(state.x).all():
            return dict(x=state.x,status='nonfinite_update',rollouts=state.rollouts,rounds=state.t,trace=trace)
    return dict(x=state.x,status='budget_exhausted',rollouts=state.rollouts,rounds=state.t,trace=trace)
