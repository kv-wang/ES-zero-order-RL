"""Gaussian ES with batch-size controls and observable alignment diagnostics.

No full gradient enters this optimizer. Each independent direction has its own
prompt batch; signs share prompts. The current batch validates a past axis.
"""
from collections import deque
import numpy as np
from es_experiment import norm,inverse_covariance_vector

DEFAULTS=dict(beta=.9,pairs=8,prompts=4,shape='isotropic',lambda_max=16.,warmup=8,
              lag=10,refresh=4,stats_beta=.8,confidence=.5,normalize_gain=False,
              axis_source='raw',radius='fixed',radius_interval=8,radius_allowance=.1,
              radius_change=1.5,sigma_min_ratio=.03,sigma_max_ratio=10.)


def predicted_descent(d,B,q,noise_ratio,lambdas):
    """Local linear Gaussian/independent homoscedastic-noise proxy, not theorem
    for binary rewards. Overall curvature and gradient magnitude cancel.
    """
    a=d/(d-1+lambdas)
    first=a*(1+(lambdas-1)*q[...,None])
    second=a*a*(1+(lambdas*lambdas-1)*q[...,None])
    return first*first/np.maximum((1+1/B)*second+(d/B)*(first+noise_ratio[...,None]),1e-30)


class BatchEllipsoidES:
    def __init__(self,x0,rates,sigma,**config):
        self.c=dict(DEFAULTS);self.c.update(config);c=self.c
        self.x=np.array(x0,dtype=float,copy=True);self.shape=self.x.shape[:-1];self.d=self.x.shape[-1]
        self.lr=np.broadcast_to(np.asarray(rates,dtype=float),self.shape)
        self.sigma=np.broadcast_to(np.asarray(sigma,dtype=float),self.shape).copy();self.sigma0=self.sigma.copy()
        if c['pairs']<4 or c['pairs']%2 or c['prompts']<1 or np.any(self.sigma<=0):raise ValueError('Invalid batch/radius')
        self.m=np.zeros_like(self.x);self.cm=self.m.copy();self.axis=self.m.copy();self.lam=np.ones(self.shape)
        self.history=deque(maxlen=c['lag']);self.t=0;self.rollouts=0
        self.s=np.zeros(self.shape);self.q=np.zeros(self.shape);self.v=np.zeros(self.shape);self.delta2=np.zeros(self.shape)
        self.planned=np.ones(self.shape);self.alignment=np.zeros(self.shape);self.reliability=np.zeros(self.shape)
        self.radius_shift=[];self.radius_center=[];self.metrics={}

    def ask(self,z):
        c=self.c;B=c['pairs'];P=c['prompts']
        if z.shape!=self.shape+(B,self.d):raise ValueError('Incorrect directions shape')
        raw=self.cm if c['axis_source']=='corrected' else self.m
        axis=raw/np.maximum(norm(raw)[...,None],1e-30)
        old=self.history[0] if len(self.history)==c['lag'] else np.zeros_like(raw)
        cosine=np.clip(np.sum(raw*old,axis=-1)/np.maximum(norm(raw)*norm(old),1e-30),-1,1)
        shape=c['shape']
        if shape=='isotropic':target=np.ones(self.shape)
        elif shape=='cosine':target=1+(c['lambda_max']-1)*np.maximum(cosine,0)**2
        elif shape=='fixed':target=np.full(self.shape,c['lambda_max'])
        elif shape=='score':target=self.planned.copy()
        elif shape=='fresh':
            quality=np.clip((self.alignment-1/self.d)/(1-1/self.d),0,1)
            target=1+(c['lambda_max']-1)*quality
        else:raise ValueError('Unknown shape')
        target=np.where(norm(raw)>1e-20,target,1.)
        refresh=self.t>=c['warmup'] and (self.t-c['warmup'])%c['refresh']==0
        if refresh:
            # Averaging in log space limits rapid upward concentration.
            self.lam=np.where(target>self.lam,np.sqrt(self.lam*target),target)
            self.axis=axis.copy()
        self.a=self.d/(self.d-1+self.lam)
        proj=np.sum(z*self.axis[...,None,:],axis=-1)
        self.eps=np.sqrt(self.a)[...,None,None]*(z+(np.sqrt(self.lam)-1)[...,None,None]*proj[...,None]*self.axis[...,None,:])
        self.audit=c['radius']=='reward' and self.t>=c['warmup'] and (self.t-c['warmup'])%c['radius_interval']==0
        self.used_sigma=self.sigma.copy();self.B=B-1 if self.audit else B
        plus=self.x[...,None,:]+self.sigma[...,None,None]*self.eps
        minus=self.x[...,None,:]-self.sigma[...,None,None]*self.eps
        if self.audit:plus[...,-1,:]=self.x;minus[...,-1,:]=self.x
        self.diagnostic_axis=axis.copy()
        self.metrics=dict(lam=self.lam.copy(),sigma=self.sigma.copy(),cosine=cosine,
                          alignment=self.alignment.copy(),reliability=self.reliability.copy(),
                          momentum_norm=norm(self.m)/max(1-c['beta']**max(self.t,1),1e-30),
                          refresh=np.full(self.shape,float(refresh)))
        return plus,minus

    def tell(self,rplus,rminus):
        c=self.c;B=self.B;P=c['prompts'];expected=self.shape+(c['pairs'],P)
        if rplus.shape!=expected or rminus.shape!=expected:raise ValueError('Return every single-answer reward')
        if not np.isfinite(rplus).all() or not np.isfinite(rminus).all():raise ValueError('Nonfinite rewards')
        diff=(rminus[...,:B,:].mean(axis=-1)-rplus[...,:B,:].mean(axis=-1))/(2*self.used_sigma[...,None])
        contributions=diff[...,None]*self.eps[...,:B,:]
        gradient=contributions.mean(axis=-2)
        v=inverse_covariance_vector(contributions,self.axis[...,None,:],self.a[...,None],self.lam[...,None])
        total=v.sum(axis=-2);energy=(v*v).sum(axis=(-2,-1))
        signal=((total*total).sum(axis=-1)-energy)/(B*(B-1))
        parallel=(v*self.diagnostic_axis[...,None,:]).sum(axis=-1)
        par=(parallel.sum(axis=-1)**2-(parallel*parallel).sum(axis=-1))/(B*(B-1))
        noise=np.maximum((energy-(total*total).sum(axis=-1)/B)/(B*(B-1)),0)
        alpha=1-c['stats_beta'];self.s=(1-alpha)*self.s+alpha*signal
        self.q=(1-alpha)*self.q+alpha*par;self.v=(1-alpha)*self.v+alpha*noise
        self.delta2=(1-alpha)*self.delta2+alpha*np.mean(diff*diff,axis=-1)
        positive=np.maximum(self.s,0)
        # This conservative denominator is a stabilizer, not a confidence bound.
        denom=positive+c['confidence']*self.v
        self.alignment=np.clip(np.maximum(self.q,0)/np.maximum(denom,1e-30),0,1)
        self.reliability=positive/np.maximum(positive+self.v,1e-30)
        gCg=self.a*(positive+(self.lam-1)*np.clip(self.q,0,positive))
        tau=np.maximum(self.delta2-gCg,0)
        noise_ratio=np.clip(tau/np.maximum(positive,1e-30),0,1e6)
        grid=np.array([1.,1.5,2.,3.,4.,6.,8.,12.,16.,24.,32.]);grid=grid[grid<=c['lambda_max']]
        score=predicted_descent(self.d,B,self.alignment,noise_ratio,grid)
        best=np.argmax(score,axis=-1)
        better=np.take_along_axis(score,best[...,None],axis=-1)[...,0]>1.05*score[...,0]
        self.planned=np.where(better,grid[best],1.)
        if c['normalize_gain']:
            gain=self.a*np.sqrt(1+(self.lam*self.lam-1)*self.alignment)
            gradient=gradient/np.maximum(gain[...,None],1.)
        if self.audit:
            # The two center rows use the same prompts as directions 0 and 1.
            centers=np.stack([rplus[...,-1,:],rminus[...,-1,:]],axis=-2)
            mutants=(rplus[...,:2,:]+rminus[...,:2,:])/2
            self.radius_shift.append((centers-mutants).mean(axis=-1))
            self.radius_center.append(centers.mean(axis=-1))
            needed=max(2,int(np.ceil(16/P)))
            if 2*len(self.radius_shift)>=needed:
                values=np.concatenate(self.radius_shift,axis=-1);cent=np.concatenate(self.radius_center,axis=-1)
                n=values.shape[-1];mean=values.mean(axis=-1)
                se=np.sqrt(np.maximum(values.var(axis=-1,ddof=1),.25/(n*P))/n)
                allowance=c['radius_allowance']*(cent.mean(axis=-1)+.5/(n*P))/(1+1/(n*P))
                change=(mean-se>allowance)|(mean+se<.5*allowance)
                desired=np.where(change,self.used_sigma*np.sqrt(allowance/np.maximum(mean,1e-30)),self.used_sigma)
                empty=np.all(cent==0,axis=-1)&np.all(values==0,axis=-1)
                desired=np.where(empty,self.used_sigma*c['radius_change'],desired)
                ratio=np.clip(desired/self.used_sigma,1/c['radius_change'],c['radius_change'])
                self.sigma=np.clip(self.used_sigma*ratio,self.sigma0*c['sigma_min_ratio'],self.sigma0*c['sigma_max_ratio'])
                self.radius_shift=[];self.radius_center=[]
        self.history.append((self.cm if c['axis_source']=='corrected' else self.m).copy())
        beta=c['beta'];self.m=beta*self.m+(1-beta)*gradient;self.cm=beta*self.cm+(1-beta)*v.mean(axis=-2)
        self.x-=self.lr[...,None]*self.m/(1-beta**(self.t+1))
        self.t+=1;self.rollouts+=2*c['pairs']*P
