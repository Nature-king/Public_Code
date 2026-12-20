"""Low-dimensional total update on top of the frozen directional item head.

Selection is confined to original development folds. Evaluation uses estimates
computed for each participant by models fit without that participant. The CCC
term is the exact change in c*denominator - numerator at training CCC c, scaled
by twice the training standard deviation. Thus it has units of score points.
We smooth absolute loss over half a questionnaire point. Fold-local auxiliary
features strip out the contribution of the current predicted score before
fitting the modification. Additional repetitions reuse the same people.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import KFold
import pandas as pd
from threadpoolctl import threadpool_limits
from profile19_study import O, W, get_inputs, group_rows, load_folds, ccc_across_rows, macro_ccc
from person20_fit import inner
from edaic_midband_gain import inputs, masks, reconcile

FEATURES=('total','dispersion','prevalence','core','item','sorted','joint')
OBJECTIVES=('mae','joint','middle')
ARMS=[(view,loss) for view in FEATURES for loss in OBJECTIVES]
BANDS=('0–9','10–14','15–24')

def design_items(train, test, y):
    """Training labels provide a single severity-independent prevalence axis."""
    q=np.vstack([train,test])
    n=len(train)
    p=q.sum(1)
    score=np.column_stack([p,*[np.maximum(p-k,0) for k in (5.,10.,15.)]])
    basis=np.column_stack([np.ones(len(p)),score])
    def normalize(z):
        centered=z-z[:n].mean(0)
        return np.clip(centered/np.maximum(z[:n].std(0),1.e-4),-3,3)/np.sqrt(z.shape[1])
    def orthogonal(z):
        residual=z-basis@np.linalg.lstsq(basis[:n],z[:n],rcond=1.e-9)[0]
        return normalize(residual)
    base=np.column_stack([np.ones(len(p)),normalize(score)])
    avg=y.mean(0)
    # Projected levels of co-occurrence and departure from item prevalence.
    delta=q-q.mean(1,keepdims=True)
    dispersion=orthogonal(np.column_stack([np.linalg.norm(delta,axis=1),q.max(1),q.min(1)]))
    prevalence=orthogonal((delta@(avg-avg.mean()))[:,None])
    core=orthogonal(q[:,:2].mean(1,keepdims=True))
    item=orthogonal(q)
    ordered=orthogonal(np.sort(q,axis=1))
    parts={'total':base[:,:0],'dispersion':dispersion,'prevalence':prevalence,'core':core,
           'item':item,'sorted':ordered,'joint':np.column_stack([item,dispersion])/np.sqrt(2.)}
    return base,parts

def calibrate(x,t,u,mode):
    n,d=x.shape
    c=float(ccc_across_rows(t,u))
    assert 0<c<1
    mu=t.mean()
    scale=t.std()
    weight=np.ones(n)/n
    if mode=='middle':
        mid=(t>=10)&(t<15)
        weight=.5*weight+.5*mid/mid.sum()
    factor=float(mode!='mae')
    # Regularize new slopes towards zero, preserving the identity as default.
    def obj(w):
        move=x@w
        err=u+move-t
        residual=np.hypot(err,.5)
        concordance=(c*(move**2+2*move*(u-mu))-2*move*(t-mu))/(2*scale)
        gradient=weight*err/residual+factor*(c*(u+move-mu)-(t-mu))/(scale*n)
        return weight@residual+factor*concordance.mean()+.05*(w@w),x.T@gradient+.1*w
    ans=minimize(obj,np.zeros(d),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8})
    assert ans.success,ans.message
    return ans.x

def fit_all(train_items,test_items,y,arms=ARMS):
    base,parts=design_items(train_items,test_items,y)
    n=len(train_items)
    t=y.sum(1)
    u=train_items.sum(1)
    held=test_items.sum(1)
    pred={'primary':held}
    for view,loss in arms:
        x=np.column_stack([base,parts[view]])
        b=calibrate(x[:n],t,u,loss)
        pred[view+'_'+loss]=np.clip(held+x[n:]@b,0,24)
    return pred

def run(stage,arms=ARMS):
    if stage=='official':
        raise ValueError('Use the separate eligibility check before retrospective scoring.')
    pid,y=inputs()
    rows=group_rows(stage,pid)
    bank={}
    for k,(seed,tr,te,inner_total,s,u,q,_,w) in enumerate(load_folds(stage,pid)):
        assert not np.intersect1d(tr,te).size and tr.max()<218
        cv=inner(stage,seed,k,tr,inner_total)
        np.testing.assert_allclose(q.sum(1),u,atol=1.e-8,rtol=0.)
        preds=fit_all(cv,q,y[tr],arms)
        preds['backbone']=s
        for name,p in preds.items():
            buf=bank.setdefault(name,{}).setdefault(seed,np.full(len(y),np.nan))
            assert np.isnan(buf[te]).all()
            buf[te]=p
    results={name:np.stack(list(v.values()))[:,rows] for name,v in bank.items()}
    assert all(np.isfinite(z).all() for z in results.values())
    return y[rows].sum(1),results

def metrics(stage,t,results):
    rows=[]
    for name,v in results.items():
        e=abs(v-t)
        row=dict(stage=stage,arm=name,n=len(t),repeats=len(v),MAE=e.mean(),
          CCC=ccc_across_rows(t,v).mean(),RMSE=np.sqrt(np.mean(e**2,axis=1)).mean())
        for label,mask in masks(t).items():
            if label!='all':row[label]=e[:,mask].mean()
        rows.append(row)
    tab=pd.DataFrame(rows)
    ref=tab[tab.arm=='primary'].iloc[0]
    tab['mae_gain']=ref.MAE-tab.MAE
    tab['ccc_gain']=tab.CCC-ref.CCC
    tab['middle_gain']=ref[BANDS[1]]-tab[BANDS[1]]
    return tab

if __name__=='__main__':
    with threadpool_limits(limits=1):
        r=metrics('original',*run('original'))
        print(r.drop(columns=['stage','n','repeats']).round(5).to_string(index=False))
