"""Inference for relative item evidence at a fixed sum. No dataset files needed.
Call fit on training rows only. At inference pass four signed evidence channels
per item, as returned by directional.evidence_features, plus predicted totals.
Optional reference rows contain unlabeled evidence from a separate cohort.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import lsq_linear
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Public_Code'))
from directional import reconcile

def centered(x):
    return x-x.mean(axis=1,keepdims=True)

def signals(x,width):
    x=np.asarray(x,dtype=float)
    if x.ndim!=3 or x.shape[1:]!=(width,4) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite n x items x 4 evidence')
    return centered(x)

@dataclass(frozen=True)
class RelativeProfile:
    template:np.ndarray
    center:np.ndarray
    slopes:np.ndarray

    @classmethod
    def fit(cls,items,evidence):
        y=np.asarray(items,dtype=float)
        if y.ndim!=2 or y.shape[1]<2 or not np.isfinite(y).all() or y.min()<0 or y.max()>3:
            raise ValueError('Training scores must be on a 0 to 3 scale')
        n,k=y.shape
        x=signals(evidence,k)
        if len(x)!=n:
            raise ValueError('Unpaired training rows')
        mu=y.mean(0)
        base=reconcile(np.broadcast_to(mu,y.shape),y.sum(1),np.ones(k))
        target=centered(y-base)
        center=x.mean(0)
        x=x-center
        scale=2*np.maximum(np.sqrt(np.mean(x*x,axis=(0,1))),1e-6)
        design=(x/scale).reshape(-1,4)
        fit=lsq_linear(np.vstack([design,2*np.eye(4)]),
                       np.r_[target.ravel(),np.zeros(4)],bounds=(0.,np.inf))
        if not fit.success:
            raise RuntimeError(fit.message)
        return cls(mu,center,fit.x/scale)

    def adjustment(self,evidence,reference=None):
        k=len(self.template)
        center=self.center if reference is None else signals(reference,k).mean(0)
        return (signals(evidence,k)-center)@self.slopes

    def predict(self,totals,evidence,reference=None):
        totals=np.asarray(totals,dtype=float)
        k=len(self.template)
        if (totals.shape!=(len(evidence),) or not np.isfinite(totals).all()
                or np.any(totals<0) or np.any(totals>3*k)):
            raise ValueError('One valid predicted total is required per row')
        delta=self.adjustment(evidence,reference)
        base=reconcile(np.broadcast_to(self.template,delta.shape),totals,np.ones(k))
        return reconcile(base+delta,totals,np.ones(k))

