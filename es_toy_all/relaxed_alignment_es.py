"""Relaxed, reward-only shape decisions. No finite-sample confidence claims.

An inconclusive batch may retain exploration. Only an axis selected before a
batch can use that batch's evidence. All modes keep trace(C)=dimension.
"""
import numpy as np
from batch_ellipsoid_es import BatchEllipsoidES
from alignment_validated_es import alignment_evidence
from es_experiment import norm,inverse_covariance_vector


class RelaxedEllipsoidES(BatchEllipsoidES):
    def __init__(self,x0,rates,sigma,*,mode='guard',lambda_max=4.,interval=4,window=8,
                 veto=True,**config):
        if mode not in ['hold','window','guard'] or interval<1 or window<1 or lambda_max<1:
            raise ValueError('Invalid shape controls')
        if config.get('radius','fixed')!='fixed':raise ValueError('This comparison fixes sigma')
        config.update(shape='isotropic',radius='fixed',lambda_max=lambda_max)
        super().__init__(x0,rates,sigma,**config)
        self.mode=mode;self.interval=interval;self.window=window;self.veto=veto
        self.pool_count=0;self.pool={};self.evidence={};self.candidate=self.axis.copy()

    def ask(self,z):
        if z.shape!=self.shape+(self.c['pairs'],self.d):raise ValueError('Incorrect directions')
        self.old_axis=self.m/np.maximum(norm(self.m)[...,None],1e-30)
        self.reorient=self.t+1>=self.c['warmup'] and (self.t+1-self.c['warmup'])%self.interval==0
        if self.mode=='window':
            if self.t>=self.c['warmup'] and self.pool_count==0:
                self.candidate=self.old_axis.copy();self.window_start=self.x.copy()
                self.pool={k:np.zeros(self.shape) for k in ['s','p','vs','vp','va']}
        else:self.candidate=self.old_axis.copy() if self.reorient else self.axis.copy()
        old=self.history[0] if len(self.history)==self.c['lag'] else np.zeros_like(self.m)
        cosine=np.sum(old*self.m,axis=-1)/np.maximum(norm(old)*norm(self.m),1e-30)
        self.proposed=1+(self.c['lambda_max']-1)*np.maximum(np.clip(cosine,-1,1),0)**2
        self.a=self.d/(self.d-1+self.lam)
        proj=np.sum(z*self.axis[...,None,:],axis=-1)
        self.eps=np.sqrt(self.a)[...,None,None]*(z+(np.sqrt(self.lam)-1)[...,None,None]*proj[...,None]*self.axis[...,None,:])
        self.used_sigma=self.sigma.copy();self.B=self.c['pairs'];self.audit=False
        self.diagnostic_axis=self.candidate.copy();self.metrics={}
        return self.x[...,None,:]+self.sigma[...,None,None]*self.eps,self.x[...,None,:]-self.sigma[...,None,None]*self.eps

    def tell(self,rplus,rminus):
        expected=self.shape+(self.c['pairs'],self.c['prompts'])
        if rplus.shape!=expected or rminus.shape!=expected:raise ValueError('Incorrect rewards')
        diff=(rminus.mean(axis=-1)-rplus.mean(axis=-1))/(2*self.used_sigma[...,None])
        h=inverse_covariance_vector(diff[...,None]*self.eps,self.axis[...,None,:],self.a[...,None],self.lam[...,None])
        e=alignment_evidence(h,self.candidate,margin=0.)
        next_axis=self.axis.copy();next_lambda=self.lam.copy();vetoed=np.zeros(self.shape,dtype=bool)
        event=False;quality=e['quality'];q=e['q_lower'];target=np.ones(self.shape)
        if self.mode=='window' and self.t>=self.c['warmup']:
            self.pool_count+=1
            for k,value in [('s',e['signal']),('p',e['parallel_signal']),('vs',e['se_signal']**2),
                            ('vp',e['se_parallel']**2),('va',e['se_advantage']**2)]:self.pool[k]+=value
            event=self.pool_count==self.window
            if event:
                k=self.pool_count;s=self.pool['s']/k;p=self.pool['p']/k
                se_s=np.sqrt(self.pool['vs'])/k;se_a=np.sqrt(self.pool['va'])/k
                advantage=np.maximum(p-s/self.d,0)
                q=np.clip(np.maximum(p,0)/np.maximum(np.maximum(s,0)+.25*se_s,1e-30),0,1)
                reliability=advantage/np.maximum(advantage+.25*se_a,1e-30)
                agreement=np.clip(np.sum(self.candidate*self.old_axis,axis=-1)**2,0,1)
                drift=norm(self.x-self.window_start)/np.maximum(self.sigma*np.sqrt(self.d),1e-30)
                quality=np.clip((q-1/self.d)/(1-1/self.d),0,1)*reliability*agreement/(1+drift*drift)
                target=1+(self.c['lambda_max']-1)*np.sqrt(quality)
                self.pool_count=0
        elif self.mode=='hold':
            event=self.reorient;target=1+(self.c['lambda_max']-1)*quality
        elif self.mode=='guard':
            event=self.reorient
            vetoed=(e['signal']>0)&(e['advantage']+e['se_advantage']<0)&self.veto
            target=np.where(vetoed,1.,self.proposed)
        if event:
            valid=norm(self.candidate)>.5;target=np.where(valid,target,1.)
            next_axis=self.candidate.copy()
            if self.mode=='guard':
                next_lambda=np.where(target>self.lam,np.sqrt(self.lam*target),target)
            else:
                # Carry concentration only to the extent the old/new axes agree.
                overlap=np.clip(np.sum(self.axis*self.candidate,axis=-1)**2,0,1)
                carry=1+(self.lam-1)*overlap
                alpha=np.where(target>carry,.5,.2)
                next_lambda=np.exp((1-alpha)*np.log(carry)+alpha*np.log(target))
            next_lambda=np.clip(next_lambda,1,self.c['lambda_max'])
        super().tell(rplus,rminus)
        self.axis=next_axis;self.lam=next_lambda;self.evidence=e
        self.evidence.update(q_lower=q,quality=quality)
        self.metrics.update(veto=vetoed.astype(float)*float(event),shape_event=np.full(self.shape,float(event)),
                            next_lambda=next_lambda.copy())


def maximize_relaxed_reward(evaluate,x0,*,learning_rate,sigma,pairs=32,prompts=4,
                            budget=32768,seed=0,mode='guard',**config):
    """evaluate(points[2B,d], prompt_ids[2B,N], rng) -> rewards[2B,N].

    Each returned scalar is ONE rollout. The controller never requests extra
    evaluations for validation. Mode is a heuristic, not a guarantee of gain.
    """
    x=np.asarray(x0,dtype=float)
    if x.ndim!=1:raise ValueError('x0 must be a vector')
    state=RelaxedEllipsoidES(x,learning_rate,sigma,pairs=pairs,prompts=prompts,mode=mode,**config)
    streams=np.random.SeedSequence(seed).spawn(2);dr,rr=[np.random.default_rng(s) for s in streams]
    cost=2*pairs*prompts;trace=[]
    for t in range(budget//cost):
        plus,minus=state.ask(dr.normal(size=(pairs,len(x))))
        ids=np.arange(pairs*prompts).reshape(pairs,prompts)
        rewards=np.asarray(evaluate(np.concatenate([plus,minus]),np.concatenate([ids,ids]),rr),float)
        if rewards.shape!=(2*pairs,prompts) or not np.isfinite(rewards).all() or np.any((rewards<0)|(rewards>1)):
            raise ValueError('Return one finite [0,1] reward per answer')
        state.tell(rewards[:pairs],rewards[pairs:])
        if t%16==0 or t==budget//cost-1:trace.append(dict(step=t+1,rollouts=state.rollouts,lambda_=float(state.lam)))
        if not np.isfinite(state.x).all():return dict(x=state.x,status='nonfinite_update',rollouts=state.rollouts,trace=trace)
    return dict(x=state.x,status='budget_exhausted',rollouts=state.rollouts,unspent=budget-state.rollouts,trace=trace)
