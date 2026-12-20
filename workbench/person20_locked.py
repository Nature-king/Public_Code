"""Fixed personal profile estimator. Input rows are paired by the caller.
The new heads use only training responses, inner out-of-fold primary item
predictions and text evidence. Predicted totals are implicit in the primary items.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from person20_fit import Allocator
from person20_model import mean_profile,centered,reconcile

def project(x,t):
    return reconcile(x,t,np.ones(8))

def check(q,x,vec):
    n=len(q)
    if (not n or q.shape!=(n,8) or x.shape!=(n,8,4) or vec.shape!=(n,8,1024)
        or not all(np.isfinite(a).all() for a in (q,x,vec)) or q.min() < -1e-8 or q.max()>3+1e-8):
        raise ValueError('Expected matched rows of 8 scores, 8 x 4 evidence, and 8 x 1024 embeddings.')

@dataclass
class PersonalProfile:
    first:Allocator
    average:np.ndarray
    slope:np.ndarray

    @classmethod
    def fit(cls,labels,inner_items,x,vec,mode='partial'):
        check(inner_items,x,vec)
        if labels.shape!=inner_items.shape or not np.isin(labels,[0,1,2,3]).all():
            raise ValueError('Training scores must be integer PHQ responses.')
        first=Allocator.train(labels,inner_items,x,mode)
        avg=vec.mean(axis=0)
        z=(vec-avg).reshape(-1,vec.shape[2])
        scale=np.square(z).sum(1).mean()
        if scale<=0:raise ValueError('No training variation in the text features.')
        target=centered(labels-first.predict(inner_items,x)).reshape(-1)
        slope=solve(z.T@z+64.*scale*np.eye(z.shape[1]),z.T@target,assume_a='pos')
        return cls(first,avg,slope)

    def components(self,items,x,vec,reference=None):
        check(items,x,vec)
        if reference is not None:
            rx,rv=reference
            if len(rx)!=len(rv) or not len(rx):raise ValueError('Misaligned reference rows.')
            mean=rv.mean(0)
        else:
            mean=self.average;rx=None
        m,g,d=self.first.components(items,x,rx)
        sem=(vec-mean)@self.slope
        return m,g,d,sem

    def predict(self,items,x,vec,reference=None):
        t=items.sum(1)
        m,g,d,sem=self.components(items,x,vec,reference)
        return project(project(m+g+d,t)+sem,t)

