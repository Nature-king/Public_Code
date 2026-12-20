"""Training-only weights on global item deviations and local evidence.
OOF global item predictions are mandatory for the training rows.
Use the native caps in the projection and in converting local increments.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import lsq_linear
from profile19_model import centered,reconcile

@dataclass(frozen=True)
class Stack:
    mean:np.ndarray
    center:np.ndarray
    caps:np.ndarray
    idx:np.ndarray
    alpha:float
    null:float
    slopes:np.ndarray

    @classmethod
    def fit(cls,y,signals,prior,total,caps,idx):
        n,k=y.shape
        # Each training row is compared with a mean computed without its labels.
        m=(y.sum(0)-y)/(n-1)
        b=reconcile(m,total,np.ones(k),limits=caps)
        p=reconcile(prior.clip(0,caps),total,np.ones(k),limits=caps)
        r=y-b
        g=p-b
        beta=np.clip((r*g).sum()/max(1.e-10,(g*g).sum()),0.,1.)
        raw=centered(signals)
        mu=raw.mean(0)
        x=raw-mu
        sd=2*np.maximum(np.sqrt(np.mean(x*x,axis=(0,1))),1.e-6)
        full=np.zeros((n,k,4))
        full[:,idx]=centered((x/sd)*(caps[idx,None]/3.))
        z=np.column_stack([g.ravel(),full.reshape(-1,4)])
        fit=lsq_linear(np.vstack([z,2*np.eye(5)[1:]]),np.r_[r.ravel(),np.zeros(4)],
                       bounds=(np.zeros(5),np.r_[1.,np.full(4,np.inf)]))
        assert fit.success
        return cls(y.mean(0),mu,caps,idx,fit.x[0],beta,fit.x[1:]/sd)

    def components(self,prior,total,signals,ref=None):
        k=len(self.mean)
        b=reconcile(np.broadcast_to(self.mean,prior.shape),total,np.ones(k),limits=self.caps)
        p=reconcile(prior.clip(0,self.caps),total,np.ones(k),limits=self.caps)
        g=p-b
        anchor=b+self.alpha*g
        mu=self.center if ref is None else centered(ref).mean(0)
        x=centered(signals)-mu
        delta=np.zeros_like(b)
        delta[:,self.idx]=centered((x@self.slopes)*(self.caps[self.idx]/3.)[None,:])
        return b+self.null*g,anchor,delta

