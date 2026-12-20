"""Secondary controls. Can cross-fitted global item predictions improve the relative model?
Estimate stack weights only on training data, using archived inner predictions.
Available for the original three CV repeats, interview split, and source for CMDC.
No fitting on target outcomes. The ten repeats have totals only for inner estimates.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from profile19_model import RelativeProfile, reconcile
from profile19_stack import Stack
from profile19_study import O,W,group_rows,get_inputs,load_folds,macro_ccc
from cross19_cmdc import target_labels,project,read_table,DRAWS,SEED
from profile19_contrast import interval

def inner_items():
    orig=np.full((218,8),np.nan)
    for i in range(5):
        with np.load(W/'edaic_overlap_frozen_folds'/f'development_42_{i}.npz') as f:
            assert np.isnan(orig[f['held']]).all()
            orig[f['held']]=f['score'][0]
    assert np.isfinite(orig).all()
    return orig

def fit(y,l,q):
    return Stack.fit(y,l,q,q.sum(1),np.full(8,3.),np.arange(8))

def edaic(stage,stats,effects):
    pid,y,sig,reverse=get_inputs(stage)
    ix=group_rows(stage,pid)
    z={};alphas=[]
    for k,(seed,tr,te,inner,s,u,q,b,w) in enumerate(load_folds(stage,pid)):
        m=RelativeProfile.fit(y[tr],sig[tr])
        ref=reconcile(np.broadcast_to(m.template,q.shape),u,np.ones(8))
        relative=m.predict(u,sig[te])
        arms={'old':q,'template':ref,'relative':relative,'shrink75':.25*q+.75*ref}
        if stage in ('original','interview'):
            key='development' if stage=='original' else 'manual_to_autonomous'
            with np.load(W/'edaic_overlap_frozen_folds'/f'{key}_{seed}_{k%5}.npz') as f:
                np.testing.assert_array_equal(f['train'],tr)
                cross=f['inner']
            np.testing.assert_allclose(cross.sum(1),inner,rtol=0,atol=3e-6)
            model=fit(y[tr],sig[tr],cross)
            null,anchor,change=model.components(q,u,sig[te])
            alphas.append(model.alpha)
            arms.update(refit_null=null,stack_off=anchor,stack=reconcile(anchor+change,u,np.ones(8)))
        for name,p in arms.items():
            np.testing.assert_allclose(p.sum(1),u,atol=1e-8,rtol=0)
            z.setdefault(name,{}).setdefault(seed,np.full_like(y,np.nan))[te]=p
    y=y[ix]
    losses={}
    for arm,values in z.items():
        p=np.stack(list(values.values()))[:,ix]
        assert np.isfinite(p).all()
        losses[arm]=np.square(p-y).mean((0,2))
        stats.append(dict(group=stage,method=arm,n=len(y),repeats=len(p),mse=losses[arm].mean(),
            mae=abs(p-y).mean(),item_ccc=macro_ccc(y,p),alpha=np.mean(alphas) if arm=='stack' else np.nan))
    draws=np.random.default_rng(419183).integers(len(y),size=(19999,len(y)),dtype=np.int32)
    for arm in ['relative','stack']:
        if arm not in losses:continue
        for ref in losses:
            if arm==ref:continue
            d=losses[ref]-losses[arm]
            lo,hi=interval(d,draws)
            effects.append(dict(group=stage,method=arm,ref=ref,gain=d.mean(),lo=lo,hi=hi))

def cmdc(stats,effects,modal):
    with np.load(W/'cmdc_residual_cache_local.npz') as f:
        data={k:f[k] for k in f.files}
    l=data['frozen_l'].astype(float)
    train=data['train_y']
    y=target_labels(data)
    m=RelativeProfile.fit(train,l[:218])
    model=fit(train,l[:218],inner_items())
    local=l[218:]
    rng=np.random.default_rng(SEED)
    def draws(n):
        sample=rng.integers(n,size=(DRAWS+1,n))
        sample[0]=np.arange(n)
        return sample,np.stack([np.bincount(s,minlength=n) for s in sample])/n
    ia,wa=draws(43);ib,wb=draws(33)
    a=np.arange(43);b=np.arange(43,76)
    all_losses={}
    pcheck=read_table(196)
    for group,mode,te,ref,weights,idx in [('TAV43','TAV',a,b,wb,ia),('T43','T',a,b,wb,ia),('T33','T',b,a,wa,ib)]:
        stem='frozen_'+mode+'_'
        s,q,d,w=[data[stem+j] for j in ['s','q','update','w']]
        raw=(q[te]+d[te]+q[43:].mean(0)+data[stem+'mu'])
        grouped={}
        rel=(local-local.mean(1,keepdims=True))
        for k in range(0,DRAWS+1,250):
            wt=weights[k:k+250];test=idx[k:k+250]
            t=(s[te][None]+s[43:].mean()-wt@s[ref,None]).clip(0,24)
            p=project((raw[None]-(wt@(q[ref]+d[ref]))[:,None,:]).clip(0,3),t,w)
            mu=project(np.broadcast_to(m.template,p.shape),t)
            def add(beta):
                z=rel@beta
                return z[te][None]-(wt@z[ref])[:,None,:]
            if k==0:
                direct=m.predict(t[0],local[te],local[ref])
                np.testing.assert_allclose(direct,project(mu+add(m.slopes),t)[0],rtol=0,atol=1e-8)
            a0=mu+model.alpha*(p-mu)
            arms={'old':p,'template':mu,'shrink75':.25*p+.75*mu,
                  'relative':project(mu+add(m.slopes),t),'refit_null':mu+model.null*(p-mu),
                  'stack_off':a0,'stack':project(a0+add(model.slopes),t)}
            for arm,pred in arms.items():
                np.testing.assert_allclose(pred.sum(2),t,rtol=0,atol=1.e-8)
                err=(pred-y[te])[np.arange(len(wt))[:,None],test]
                grouped.setdefault(arm,[]).append(np.stack([np.square(err).mean((1,2)),abs(err).mean((1,2))]))
                if k==0:
                    stats.append(dict(group=group,method=arm,n=len(te),repeats=1,mse=grouped[arm][0][0,0],
                         mae=grouped[arm][0][1,0],item_ccc=macro_ccc(y[te],pred[:1]),alpha=model.alpha if arm=='stack' else np.nan))
                    if arm=='relative':
                        check=pcheck.query('group==@group and arm=="contrast_centered"').iloc[0]
                        np.testing.assert_allclose(stats[-1]['mse'],check.mse,rtol=0,atol=1.e-8)
        curves={key:np.hstack(v) for key,v in grouped.items()}
        all_losses[group]=curves
        for method in ['relative','stack']:
            for ref in curves:
                if ref==method:continue
                gain=(curves[ref]-curves[method])[0]
                lo,hi=np.quantile(gain[1:],[.025,.975])
                effects.append(dict(group=group,method=method,ref=ref,gain=gain[0],lo=lo,hi=hi))
    for method in all_losses['T43']:
        diff=all_losses['T43'][method]-all_losses['TAV43'][method]
        for j,key in enumerate(['MSE','MAE']):
            lo,hi=np.quantile(diff[j,1:],[.025,.975])
            modal.append(dict(method=method,metric=key,n=43,T=all_losses['T43'][method][j,0],
                    TAV=all_losses['TAV43'][method][j,0],gain=diff[j,0],lo=lo,hi=hi))

if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        stats=[];effects=[];modal=[]
        for stage in ['original','extra','interview']:
            edaic(stage,stats,effects)
        if '--retrospective' in sys.argv:edaic('official',stats,effects)
        cmdc(stats,effects,modal)
        for data,path in [(stats,'表219_条目相对证据与强收缩基线'),(effects,'表220_折外融合与简单收缩配对差值'),
                          (modal,'表221_CMDC同一43人_相对证据与模态增益')]:
            pd.DataFrame(data).to_csv(O/(path+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10f')
        print(pd.DataFrame(stats).pivot(index='group',columns='method',values='mse').round(5).to_string())
        print(pd.DataFrame(modal).query('method=="relative"').round(5).to_string(index=False))
