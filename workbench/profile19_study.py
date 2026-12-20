"""Post hoc E-DAIC study. The evaluation stage is explicitly requested at the CLI.
All development splits use participant-level baseline predictions from the same frozen pipeline.
The official split has been inspected in earlier projects. No model selection on that split.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from sklearn.model_selection import KFold
import edaic_midband_assessment as archive
from edaic_midband_extra import EXTRA
from edaic_midband_gain import W, O, inputs, SEEDS, reconcile
from directional import blend_margins, evidence_features
from evidence import load_original_evidence
from comparisons import ccc_across_rows, macro_ccc, match_projected
from types import SimpleNamespace

STAGES = {'original':archive.A,'extra':archive.C,'interview':archive.B,'official':archive.F}
MORE=tuple(archive.FRESH)+tuple(EXTRA)
LEVELS=np.arange(4,dtype=float)
def get_inputs(stage):
    pid,y=inputs()
    with np.load(W/'ext_cache/edaic_m3.npz',allow_pickle=False) as data:
        meta=SimpleNamespace(pids=data['pids'].astype(int),split=data['split'])
        take=np.flatnonzero(meta.split!='test')
        np.testing.assert_array_equal(meta.pids[take],pid)
        if stage=='official':
            test=np.flatnonzero(meta.split=='test')
            take=np.r_[take,test]
            pid=meta.pids[take]
            from global_scores import ITEM_COLUMNS
            labels=pd.read_csv('F:/dataset/AVEC2019-EDAIC/labels/detailed_lables.csv')
            labels.columns=labels.columns.str.strip()
            y=labels.set_index('Participant').loc[pid,list(ITEM_COLUMNS)].to_numpy(float)
            assert np.isin(y,[0,1,2,3]).all()
            np.testing.assert_array_equal(y.sum(1),data['y'][take])
    full,focus,other,turns=load_original_evidence(meta,W)
    margins=blend_margins(full[take],focus[take],other[take])
    _,local=evidence_features(margins,turns[take])
    _,reverse=evidence_features(-margins,turns[take])
    return pid,y,local.astype(float),reverse.astype(float)

def load_folds(stage,pid):
    # Additional random seeds reuse the same people, with ten independent fold allocations.
    if stage=='extra':
        for seed in MORE:
            for k,(train,held) in enumerate(KFold(5,shuffle=True,random_state=seed).split(pid)):
                with np.load(archive.D/f'cv_{seed}_{k}.npz',allow_pickle=False) as data:
                    for ids,label in [(train,'train_pid'),(held,'held_pid')]:
                        np.testing.assert_array_equal(pid[ids],data[label])
                    yield seed,train,held,*(data[c] for c in ['u0','s','u','q','b','w'])
    else:
        yield from archive.loader(STAGES[stage],pid)

def group_rows(stage,pid):
    if stage=='official':return np.arange(218,len(pid))
    if stage=='interview':return np.flatnonzero(pid>=600)
    return np.arange(len(pid))

def conditional_probs(logits,totals):
    """Exact conditional marginal probabilities via forward polynomials + reverse derivatives.
    Rescaling each item's four potentials by its maximum cancels after conditioning.
    """
    n=logits.shape[0]
    shift=logits.max(axis=2,keepdims=True)
    weights=np.exp(logits-shift)
    f=np.zeros((9,n,25))
    f[0,:,0]=1
    for j in range(8):
        for k in range(4):
            f[j+1,:,k:]+=f[j,:,:25-k]*weights[:,j,k,None]
    r=np.arange(n)
    mass=f[8,r,totals]
    if np.any(mass<=0):
        raise FloatingPointError('Zero conditional mass')
    dual=np.zeros((n,25))
    dual[r,totals]=1.
    marginals=np.empty_like(weights)
    for j in range(7,-1,-1):
        previous=np.zeros_like(dual)
        for k in range(4):
            term=dual[:,k:]*weights[:,j,k,None]
            marginals[:,j,k]=np.einsum('ij,ij->i',term,f[j,:,:25-k])/mass
            previous[:,:25-k]+=term
        dual=previous
    return np.log(mass)+shift.sum(axis=(1,2)),marginals

def profile_expectation(logits,pred):
    lower=np.floor(pred).astype(int)
    upper=np.minimum(lower+1,24)
    alpha=(pred-lower)[:,None]
    _,marginals=conditional_probs(np.concatenate([logits,logits]),np.r_[lower,upper])
    low,high=np.split(marginals@LEVELS,2)
    result=low+alpha*(high-low)
    np.testing.assert_allclose(result.sum(1),pred,rtol=0,atol=1e-9)
    return result

def fit(y,channels,unconstrained=False):
    """Conditional partial-credit model with four evidence slopes tied across eight symptoms."""
    n=len(y)
    observed=np.eye(4)[y.astype(int)]
    total=y.sum(1).astype(int)
    width=channels.shape[-1]
    def value(theta):
        offsets=theta[:32].reshape(1,8,4)
        slopes=theta[32:]
        logits=offsets+(channels@slopes)[:,:,None]*LEVELS
        logsum,marginals=conditional_probs(logits,total)
        diff=marginals-observed
        gradient=np.r_[diff.sum(0).ravel(),np.einsum('ij,ijk->k',diff@LEVELS,channels)]
        objective=logsum.sum()-np.sum(observed*logits)
        penalty=np.r_[np.ones(32),np.full(width,4.)]
        return (objective+.5*np.dot(theta,theta*penalty))/n,(gradient+theta*penalty)/n
    bounds=[(-12.,12.)]*32+[((-6. if unconstrained else 0.),6.)]*width
    ans=minimize(value,np.zeros(32+width),jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':250,'ftol':1e-11,'gtol':1e-7})
    assert ans.success,ans.message
    return ans.x[:32].reshape(1,8,4),ans.x[32:]

def normalized(train,test):
    base=train.mean(0)
    scale=2.*np.maximum(train.std((0,1)),1.e-6)
    return (train-base)/scale,(test-base)/scale

def evaluate_fold(y,train,test,flip,total,raw,original,w,mode):
    prior=reconcile(raw,total,w)
    result={'projected_initial':prior,'original':original,'half':(original+prior)/2}
    x,z=normalized(train,test)
    null,_=fit(y,x[:,:,:0])
    offset,beta=fit(y,x)
    def infer(v):return profile_expectation(offset+(v@beta)[:,:,None]*LEVELS,total)
    result['severity_prior']=profile_expectation(np.broadcast_to(null,(len(test),8,4)),total)
    result['conditional']=infer(z)
    result['conditional_off']=infer(np.zeros_like(z))
    result['joint_half']=.5*(original+result['conditional'])
    result['prior_half']=.5*(original+result['conditional_off'])
    result['initial_half']=.5*(prior+result['conditional'])
    if mode=='controls':
        train_t=y.sum(1)
        design=np.column_stack([np.ones(len(y)),train_t])
        slopes=np.linalg.lstsq(design,y,rcond=None)[0]
        affine=np.column_stack([np.ones(len(test)),total])@slopes
        bandwidth=max(1.,1.06*np.std(train_t)*len(y)**(-.2))
        kernel=softmax(-.5*((total[:,None]-train_t[None])/bandwidth)**2,axis=1)
        for name,base in [('affine',affine),('smooth',kernel@y),('mean',np.broadcast_to(y.mean(0),raw.shape))]:
            shape=reconcile(base,total,np.ones(8))
            result[name]=shape
            result[name+'_half']=.5*(original+shape)
        template=result['mean']
        result['shrink_initial']=.5*(prior+template)
        result['shrink_75']=.25*original+.75*template
        result['shrink_25']=.75*original+.25*template
        result['severity_half']=.5*(original+result['severity_prior'])
        result['initial_severity_half']=.5*(prior+result['severity_prior'])
        result['uniform_half']=.5*(original+total[:,None]/8.)
        result['double_centered']=reconcile(original+result['conditional']-result['conditional_off'],total,np.ones(8))
        result['rotated_prior_half']=.5*(original+np.roll(result['severity_prior'],1,axis=1))
        # Match ablated and active profiles at a common radius after projection.
        result['reverse']=infer(normalized(train,flip)[1])
        for k in range(1,8):result[f'rotate{k}']=infer(np.roll(z,k,axis=1))
        alt,b=fit(y,x,True)
        result['free']=profile_expectation(alt+(z@b)[:,:,None]*LEVELS,total)
    return result

def study(stage,mode='basic'):
    pid,y,local,rev=get_inputs(stage)
    index=group_rows(stage,pid)
    scores={}
    for seed,tr,te,inner,base,u,q,b,w in load_folds(stage,pid):
        assert not np.intersect1d(tr,te).size and np.all(tr<218)
        arms=evaluate_fold(y[tr],local[tr],local[te],rev[te],u,b,q,w,mode)
        for name,values in arms.items():
            np.testing.assert_allclose(values.sum(1),u,atol=1e-8,rtol=0)
            assert values.min()>=-1.e-9 and values.max()<3+1e-9
            buf=scores.setdefault(name,{}).setdefault(seed,np.full_like(y,np.nan))
            assert np.isnan(buf[te]).all()
            buf[te]=values
    result={key:np.stack(list(records.values()))[:,index] for key,records in scores.items()}
    assert all(np.isfinite(x).all() for x in result.values())
    return y[index],result,list(scores['original'])

def summarize(y,predictions):
    table=[]
    for name,p in predictions.items():
        if name.startswith('rotate'):continue
        mse=np.mean((p-y)**2)
        mae=np.mean(abs(p-y))
        table.append(dict(method=name,item_mse=mse,item_mae=mae,item_ccc=macro_ccc(y,p),
                          total_mae=np.mean(abs(p.sum(2)-y.sum(1))),total_ccc=ccc_across_rows(y.sum(1),p.sum(2)).mean()))
    return pd.DataFrame(table)

def verify_dp():
    from itertools import product
    grid=np.array(list(product(range(4),repeat=8)))
    totals=np.array([0,1,8,13,17,23,24])
    logits=np.random.default_rng(988).normal(size=(len(totals),8,4))
    mass,p=conditional_probs(logits,totals)
    for j,t in enumerate(totals):
        subset=grid[grid.sum(1)==t]
        z=logits[j,np.arange(8),subset].sum(1)
        np.testing.assert_allclose(np.log(np.exp(z).sum()),mass[j],atol=1e-10)
        np.testing.assert_allclose(softmax(z)@subset,p[j]@LEVELS,atol=1e-10)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        verify_dp()
        for group in sys.argv[1:] or ['original']:
            y,results,seeds=study(group,'controls')
            print(group,summarize(y,results).round(6).to_string(index=False),flush=True)

