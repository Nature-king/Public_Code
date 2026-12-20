"""Symptom-specific evidence features and a training-only shared estimator.
Requires existing participant-order aligned caches. Never accepts held outcomes.
"""
from pathlib import Path
import numpy as np
from dataclasses import dataclass
from scipy.optimize import nnls
from scipy.special import softmax
from profile19_model import centered, reconcile
from directional import blend_margins,directional_channels
from evidence import load_original_evidence
from types import SimpleNamespace
from person20_inputs import W,CACHE

def slots(view,pids):
    with np.load(CACHE/(view+'.npz'),allow_pickle=False) as f:
        take=np.array([{str(v):j for j,v in enumerate(f['ids'])}[str(i)] for i in pids])
        assert len(set(take))==len(take)
        pos=f['positions'][take]
        slot=f['slot'][take]
        multi=f['direction'][take].astype(float)
        sim,yes,no,off=[f[k] for k in ['sim','pos','neg','offset']]
    if view=='source':
        with np.load(W/'ext_cache/edaic_m3.npz') as f:
            meta=SimpleNamespace(pids=f['pids'].astype(int),split=f['split'])
            np.testing.assert_array_equal(meta.pids[take],pids)
        whole,focal,nb,order=load_original_evidence(meta,W)
        d=blend_margins(whole[take],focal[take],nb[take]).astype(float)
        np.testing.assert_array_equal(order[take],pos)
    else:
        d=multi
    return take,slot,pos,d,multi,sim,yes,no,off

def kernel_inputs(view,pids):
    take,sl,pos,d,multi,sim,yes,no,off=slots(view,pids)
    item=np.arange(8)[None,:,None]
    n=len(pos)
    assert pos.min()>=0
    flat=pos.reshape(n,-1)
    overlap=flat[:,:,None]==flat[:,None,:]
    counts=overlap.sum(-1).reshape(pos.shape)
    def exclusive(v):
        other=np.einsum('bij,bj->bi',overlap,v.reshape(n,-1)).reshape(v.shape)
        return v-other/counts
    def avg(s):
        sums=np.add.reduceat(s,off[:-1],axis=0)
        return (sums/np.diff(off)[:,None])[take,:,None]
    def spread(s):
        return np.sqrt(np.maximum(avg(s*s)-avg(s)**2,1e-9))
    # Suppress turns that match every symptom and within-interview topic density.
    specific=sim-sim.mean(1,keepdims=True)
    valence=yes-no
    orientation=valence-valence.mean(1,keepdims=True)
    s=sim[sl,item];r=specific[sl,item];v=orientation[sl,item]
    adj=r-avg(specific)
    f=np.concatenate([off[take,None],off[take+1,None]],axis=1)
    # Recompute the top six after suppressing shared content.
    srank=np.stack([np.argsort(-specific[i:j],axis=0,kind='stable')[:6].T+i for i,j in f])
    sharp=specific[srank,item]-avg(specific)
    own=v-avg(orientation)
    sharp_own=orientation[srank,item]-avg(orientation)
    def pool(z):
        return np.stack([z.max(2),z.mean(2)],axis=2)
    def signed(v):
        return np.concatenate([pool(v.clip(0)), -pool((-v).clip(0))],axis=2)
    def dc(v):
        return directional_channels(v,pos)
    a=dc(d);m=dc(multi)
    assert a.shape==(n,8,4)
    raw=s-avg(sim)
    # Four disjoint feature families. "topic" does not use polarity.
    parts=dict(local=a,multi=m,competition=dc(exclusive(d)),independent=dc(d/counts),
               rank=dc(d*np.reciprocal(np.arange(1.,7.))),
               topic=pool(raw),specific=pool(sharp),valence=signed(sharp_own),
               mention=pool(adj),orient=signed(own),direct=pool(yes[sl,item]-avg(yes)),
               weighted=dc(d*softmax(adj/np.maximum(spread(specific),1e-5),axis=2)*6.))
    return parts

def mean_profile(mu,total):
    return reconcile(np.broadcast_to(mu,(len(total),8)),total,np.ones(8))

@dataclass
class Shared:
    mean:np.ndarray
    center:np.ndarray
    coef:np.ndarray
    @classmethod
    def train(cls,y,x,residual=None,penalty=4.):
        if residual is None:residual=y-mean_profile(y.mean(0),y.sum(1))
        z=centered(x)
        mu=z.mean(0)
        z=z-mu
        k=z.shape[-1]
        scale=np.sqrt(k)*np.maximum(np.sqrt(np.mean(z*z,(0,1))),1.e-6)
        design=(z/scale).reshape(-1,k)
        beta=nnls(np.vstack((design,np.sqrt(penalty)*np.eye(k))),
                  np.r_[centered(residual).ravel(),np.zeros(k)])[0]
        return cls(y.mean(0),mu,beta/scale)
    def change(self,x,ref=None):
        offset=self.center if ref is None else centered(ref).mean(0)
        return (centered(x)-offset)@self.coef
    def predict(self,x,total,ref=None):
        return reconcile(mean_profile(self.mean,total)+self.change(x,ref),total,np.ones(8))

def join(parts,keys):
    return np.concatenate([parts[k] for k in keys.split('+')],axis=2)

SCREEN=['local','multi','competition','independent','rank','weighted','topic','mention','specific','direct','orient','valence',
        'local+competition','local+multi','local+topic','local+specific','local+valence','local+specific+valence',
        'local+mention+orient','local+direct']

