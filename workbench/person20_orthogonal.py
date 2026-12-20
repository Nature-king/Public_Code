"""Projected deviations after accounting for the usual shape at the predicted score.
Calibration uses only inner held-out estimates. All fitted personal coefficients
are nonnegative, then centered so no score can be added or removed in aggregate.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import lsq_linear
from person20_fit import centers,design
from person20_model import mean_profile,reconcile,centered

def fit_trend(t,v):
    a=np.column_stack([np.ones(len(t)),t])
    return np.linalg.lstsq(a,v.reshape(len(v),-1),rcond=None)[0].reshape(2,*v.shape[1:])
def trend(t,b):
    return b[0]+t.reshape(len(t),*([1]*(b.ndim-1)))*b[1]
def fit_weights(y,g,x,pooled='partial',limit=1.):
    n,k=g.shape
    a=design(g,pooled!='tied')
    denom=np.maximum(np.mean(x*x,axis=(0,1))**.5,1e-6)*np.sqrt(max(x.shape[2],1))
    z=x/denom
    p=a.shape[2];d=x.shape[2]
    b=np.concatenate((a,z),axis=2).reshape(n*k,p+d)
    rows=[b]
    if pooled=='partial':
        rows.append(np.column_stack([(np.eye(k)-1/k)*np.sqrt(np.sum(a*a)/k),np.zeros((k,d))]))
    if d:rows.append(np.column_stack([np.zeros((d,p)),2.*np.eye(d)]))
    mat=np.vstack(rows)
    fit=lsq_linear(mat,np.r_[y.ravel(),np.zeros(len(mat)-n*k)],
                   bounds=(np.zeros(p+d),np.r_[np.full(p,limit),np.full(d,np.inf)]),tol=1.e-10)
    assert fit.success
    return fit.x[:p],fit.x[p:]/denom
@dataclass
class Specific:
    mean:np.ndarray
    usual:np.ndarray
    prior_trend:np.ndarray
    local_trend:np.ndarray
    weight:np.ndarray
    beta:np.ndarray

    @classmethod
    def train(cls,y,q,x,pool='partial'):
        t=q.sum(1)
        template=reconcile(centers(y),t,np.ones(8))
        r=centered(y-template);g=q-template;z=centered(x)
        b,c,d=[fit_trend(t,u) for u in (r,g,z)]
        weight,beta=fit_weights(r-trend(t,b),g-trend(t,c),z-trend(t,d),pool)
        return cls(y.mean(0),b,c,d,weight,beta)
    def components(self,q,x,reference=None):
        t=q.sum(1)
        m=mean_profile(self.mean,t)
        usual=trend(t,self.usual)
        g=q-m-trend(t,self.prior_trend)
        z=centered(x)-trend(t,self.local_trend)
        if reference is not None:
            raw,scores=reference
            z=z-(centered(raw)-trend(scores,self.local_trend)).mean(0)
        return m,usual,centered(g*self.weight),centered(z@self.beta)

def project(x,t):
    return reconcile(x,t,np.ones(8))

