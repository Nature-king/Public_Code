"""Estimate symptom-specific reliability from training-side held-out predictions.
The template uses the fold mean before sum adjustment. Each deviation column
sums to zero within a person. No held responses or true totals enter prediction.
"""
import numpy as np
from dataclasses import dataclass
from scipy.optimize import lsq_linear
from person20_model import mean_profile,reconcile,centered,W,CACHE

def inner(stage,seed,k,tr,inner_total):
    if stage in ('original','interview'):
        tag='development' if stage=='original' else 'manual_to_autonomous'
        with np.load(W/'edaic_overlap_frozen_folds'/f'{tag}_{seed}_{k%5}.npz') as f:
            np.testing.assert_array_equal(f['train'],tr)
            q=f['inner']
    elif stage=='extra':
        with np.load(CACHE/f'inner_cv_{seed}_{k%5}.npz') as f, np.load(W/'edaic_midband_newfolds'/f'cv_{seed}_{k%5}.npz') as orig:
            np.testing.assert_array_equal(f['tr'],orig['tr'])
            q=f['items']
    elif stage=='official':
        from profile19_ablation import inner_items
        q=inner_items()
    else:raise ValueError(stage)
    np.testing.assert_allclose(q.sum(1),inner_total,rtol=0,atol=3e-6)
    return q

def centers(y):
    # Inner fold means use only cases used to produce each cross-fitted prediction.
    from sklearn.model_selection import KFold
    mu=np.full_like(y,np.nan)
    for a,b in KFold(5,shuffle=True,random_state=42).split(y):mu[b]=y[a].mean(0)
    return mu

def design(g,specific):
    if not specific:return g[...,None]
    return centered(g[...,None]*np.eye(g.shape[1]))

@dataclass
class Allocator:
    template:np.ndarray
    mu:np.ndarray
    global_weight:np.ndarray
    slope:np.ndarray
    item_local:bool
    @classmethod
    def train(cls,y,q,x,variant='partial',item_local=False):
        n,k=y.shape
        t=q.sum(1)
        m=reconcile(centers(y),t,np.ones(k))
        r=centered(y-m)
        assert q.shape==y.shape and len(x)==len(y)
        g=q-m
        z=centered(x);mu=z.mean(0)
        z=z-mu
        dim=z.shape[2]
        spread=np.maximum(np.sqrt(np.mean(z**2,(0,1))),1.e-6)*np.sqrt(max(1,dim))
        if item_local:
            v=z/spread
            z=centered(v[:,:,:,None]*np.eye(k)[:,None,:]).reshape(n,k,dim*k)
        else:z=z/spread
        base=design(g,variant!='tied')
        if variant=='none':base=base[:,:,:0]
        if variant=='quarter':
            r-=.25*g
            base=base[:,:,:0]
        a=base.shape[2];b=z.shape[2]
        mat=np.concatenate([base,z],axis=2).reshape(n*k,a+b)
        blocks=[mat]
        # Half pooling when the design is balanced. Common coefficient unpenalized.
        if variant=='partial':
            norm=np.sqrt(np.sum(base**2)/k)
            blocks.append(np.column_stack([norm*(np.eye(k)-1/k),np.zeros((k,b))]))
        if b:
            if item_local:
                # Retain one shared coefficient per channel and regularize item departures.
                v=np.kron(np.eye(dim),np.eye(k)-1./k)
                blocks.append(np.column_stack([np.zeros((b,a)),np.sqrt(n/dim)*v]))
            blocks.append(np.column_stack([np.zeros((b,a)),2.*np.eye(b)]))
        mat=np.vstack(blocks)
        fit=lsq_linear(mat,np.r_[r.ravel(),np.zeros(len(mat)-n*k)],
             bounds=(np.zeros(a+b),np.r_[np.ones(a),np.full(b,np.inf)]),tol=1.e-10)
        assert fit.success
        weight=fit.x[:a] if a else np.array([.25 if variant=='quarter' else 0.])
        slope=fit.x[a:].reshape(dim,k).T/spread if item_local else fit.x[a:]/spread
        return cls(y.mean(0),mu,weight,slope,item_local)
    def components(self,q,x,ref=None):
        t=q.sum(1)
        m=mean_profile(self.template,t)
        g=centered((q-m)*self.global_weight)
        z=centered(x)-(self.mu if ref is None else centered(ref).mean(0))
        local=centered((z*self.slope).sum(2)) if self.item_local else z@self.slope
        return m,g,local
    def predict(self,q,x,ref=None):
        t=q.sum(1)
        m,g,d=self.components(q,x,ref)
        return reconcile(m+g+d,t,np.ones(8))
