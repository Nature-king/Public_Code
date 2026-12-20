"""Reusable participant-fold providers and invariants. No target-score features."""
from pathlib import Path
from types import SimpleNamespace as NS
from functools import lru_cache
from threadpoolctl import threadpool_limits
import pandas as pd,numpy as np
from scipy.linalg import solve
from affect23 import C,W,groups
from profile19_study import get_inputs,load_folds,group_rows,ccc_across_rows as ccc,macro_ccc
from person20_fit import inner
from person20_eval import save,O
from seven21_model import pr,features,NEW
from focus22_features import OUT,FOCUS,REST,TARGET,inputs
from views23 import load
from sklearn.model_selection import KFold
from scipy.special import softmax
@lru_cache(maxsize=4)
def dataset(stage):
    pid,y,_,_=get_inputs(stage)
    take=group_rows(stage,pid)
    with np.load(OUT/f'locked_{stage}.npz') as f:
        full=f['template'];old=f['assigned'];p21=f['previous_same_subtotal']
    assert len(take)==full.shape[1]
    folds=[];seedpos={}
    for k,(seed,tr,te,ins,s,u,q,b,w) in enumerate(load_folds(stage,pid)):
        assert tr.max()<218 and not np.intersect1d(tr,te).size
        rep=seedpos.setdefault(seed,len(seedpos))
        row=np.searchsorted(take,te)
        np.testing.assert_array_equal(take[row],te)
        np.testing.assert_allclose(full[rep,row].sum(1),u,atol=1e-7,rtol=0)
        cv=inner(stage,seed,k,tr,ins)
        folds.append(NS(rep=rep,row=row,tr=tr,te=te,cv=cv,u=u,s=s,q=q,y=y[tr],num=k,
                        m=full[rep,row][:,FOCUS],prior=old[rep,row][:,FOCUS],pred=cv.sum(1)))
    return NS(stage=stage,pid=pid,y=y,idx=take,Y=y[take],folds=folds,full=full,old=old,p21=p21,
              template=full[:,:,FOCUS],total=full.sum(2),n=len(take),reps=len(full))
def cn_group(tag):
    with np.load(NEW/f'cn_{tag}.npz') as f:
        t=f['template'][:,TARGET];triple=f['capacity_duet'][:,TARGET];y=f['labels']
        total=f['full_personal'].sum(1)
    a=np.arange(43);b=np.arange(43,76)
    te,ref=(b,a) if tag=='T33' else (a,b)
    assert len(y)==len(te)
    return NS(name=tag,te=te,ref=ref,m=t,y=y,total=total)
@lru_cache(maxsize=3)
def source_features(level='dev'):
    if level=='cn':
        side='target';pid=groups(side)
    else:
        side='source'
        pid=dataset('original').pid if level=='dev' else groups(side)
    z=load(side,pid)
    x=inputs(pid,side,False);se=features(side,pid)
    z['single']=x['single']
    z['nli22']=np.concatenate([x[k] for k in ['single','dual','specific']],2)
    z['cue21']=.5*(se.f['matched']+se.f['balanced'])
    z['aligned']=z['cue21'][:,TARGET]
    z['voice22']=None
    if level=='full':
        dev=dataset('original').pid
        lookup={str(x):j for j,x in enumerate(pid)}
        ix=[lookup[str(k)] for k in dev]+[j for j,k in enumerate(pid) if k not in set(dev)]
        assert len(ix)==274
        with np.load(W/'ext_cache/edaic_m3.npz') as m:off=m['pids'][m['split']=='test']
        np.testing.assert_array_equal(pid[ix[218:]],off)
        z={k:v[ix] if v is not None else None for k,v in z.items()}
    return z
def dcenter(v):
    return v-v.mean(axis=1,keepdims=True)
def fastproj(a,t):
    # Symmetric projection to a constrained three-item subtotal.
    a=np.asarray(a);t=np.asarray(t)
    raw=a+((t-a.sum(-1))/a.shape[-1])[...,None]
    ix=(raw.min(-1)<-1e-10)|(raw.max(-1)>3+1.e-10)
    if ix.any():
        b=a[ix];s=t[ix]
        lo=np.min(-b,axis=1);hi=np.max(3-b,axis=1)
        for _ in range(42):
            h=(lo+hi)*.5
            low=np.clip(b+h[:,None],0,3).sum(1)<s
            lo=np.where(low,h,lo);hi=np.where(low,hi,h)
        raw[ix]=np.clip(b+(lo+hi)[:,None]*.5,0,3)
    return np.clip(raw,0,3)
def stack_output(data,func):
    reg={};n=data.n;reps=data.reps
    for fold in data.folds:
        values=func(fold)
        for key,z in values.items():
            tab=reg.setdefault(key,np.full((reps,n,*z.shape[1:]),np.nan))
            assert np.isnan(tab[fold.rep,fold.row]).all()
            tab[fold.rep,fold.row]=z
    for key,x in reg.items():
        if not np.isfinite(x).all():raise ValueError(key)
    return reg
def summary(data,reg):
    truth=data.Y[:,FOCUS];m=data.template
    rows=[]
    for key,x in reg.items():
        assert x.shape==m.shape and np.isfinite(x).all()
        assert x.min()>=-1e-9 and x.max()<=3+1e-9
        np.testing.assert_allclose(x.sum(2),m.sum(2),atol=1e-8,rtol=0)
        err=truth-x;ref=truth-m
        gain=ref**2-err**2
        count=(gain.mean(1)>1.e-10).sum(0)
        agg=gain.mean((0,1));mag=np.mean(abs(x-m))
        half=(ref[:,:,:2].mean(2)**2-err[:,:,:2].mean(2)**2).mean()
        gap=.25*((ref[:,:,0]-ref[:,:,1])**2-(err[:,:,0]-err[:,:,1])**2).mean()
        np.testing.assert_allclose(gap+half,agg[:2].mean(),atol=1.e-9)
        rows.append(dict(stage=data.stage,arm=key,n=data.n,repeats=data.reps,gain=agg.mean(),IF_gain=agg[:2].mean(),
          interest=agg[0],fatigue=agg[1],attention=agg[2],both_positive=(gain.mean(1)[:,:2]>1e-10).all(1).sum(),
          gap=gap,pair_mean=half,mae_gain=(abs(ref)-abs(err)).mean(),MAE=abs(err).mean(),MSE=(err**2).mean(),
          CCC=macro_ccc(truth,x),size=mag,I_wins=count[0],F_wins=count[1],C_wins=count[2],
          I_mae=(abs(ref)-abs(err))[:,:,0].mean(),F_mae=(abs(ref)-abs(err))[:,:,1].mean()))
    return pd.DataFrame(rows)
def tabscore(stage,y,out,base='primary'):
    u=out[base];middle=(y>=10)&(y<=14);rows=[]
    for k,x in out.items():
        assert x.shape==u.shape and np.isfinite(x).all() and x.min()>=-1e-8 and x.max()<=24+1.e-8
        gain=abs(y-u)-abs(y-x)
        inc=ccc(y,x)-ccc(y,u)
        rows.append(dict(stage=stage,arm=k,n=len(y),reps=len(x),mae=abs(y-x).mean(),ccc=ccc(y,x).mean(),
          mae_gain=gain.mean(),ccc_gain=inc.mean(),middle=abs((y-x)[:,middle]).mean(),
          mid_gain=gain[:,middle].mean(),worst_mid_gain=gain[:,middle].min(),
          joint=((gain.mean(1)>1.e-9)&(inc>1.e-9)).sum(),rmse=np.mean(np.sqrt(((y-x)**2).mean(1))),
          low_gain=gain[:,y<10].mean(),high_gain=gain[:,y>14].mean(),moves=(abs(u-x)>1e-7).sum()/len(x),
          change=abs(u-x).mean(),max_step=abs(u-x).max()))
    return pd.DataFrame(rows)
def audit(inputs):
    m=inputs
    for d in (3,8):
        n=1234;a=np.random.default_rng(2302).normal(size=(n,d))*2
        y=np.linspace(0,d*3,n)
        np.testing.assert_allclose(fastproj(a,y),pr(a,y),rtol=0,atol=1.e-9)
    assert m.old.shape==m.full.shape
if __name__=='__main__':
    with threadpool_limits(1):
        train=dataset('original')
        audit(train)
        print('development',train.n,train.reps,len(train.folds),source_features()['facet'].shape)
        print('CN reference',cn_group('TAV43').m.shape,cn_group('T33').m.shape,source_features('cn')['facet'].shape)

