"""Exploratory severity audit. Development predictions only, no official files.
Use pre-existing nested predictions from edaic_{overlap_frozen_folds,backbone_resampling,head_resampling}.
Train within outer folds on inner out-of-fold scores. Learn retained fractions of directional
updates for each direction and three soft bands of the INITIAL prediction. Band probabilities
are empirical frequencies among 128 bootstrap fits of the backbone. Never use test labels
for membership. Minimize worst excess absolute error versus the better of two endpoints
in each training band, plus pooled error, regularized toward retaining the full correction.
Post hoc study after inspecting development outcomes. Not an independent replication.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'Public_Code'))
from directional import reconcile
from comparisons import ccc_across_rows,macro_ccc
O=W.parent/'paper'/'图'/'CMPB定稿'/'表'/'探索性分析'
SEEDS=(2024,42,7)
BANDS=['0–9','10–14','15–24']
# No model promotion unless all three groups improve vs backbone, middle improves in
# every repeat vs frozen, overall MAE and total CCC and item MSE do not worsen vs frozen.
def masks(t):
    return {'all':t>=0,**dict(zip(BANDS,[t<10,(t>=10)&(t<15),t>=15]))}
def inputs():
    with np.load(W/'ext_cache/edaic_m3.npz',allow_pickle=False) as m:
        dev=m['split']!='test'
        pid=m['pids'][dev].astype(int)
        totals=m['y'][dev]
    f=pd.read_csv('F:/dataset/AVEC2019-EDAIC/labels/detailed_lables.csv',usecols=lambda k: k=='Participant' or k.startswith('PHQ8_'))
    y=f.set_index('Participant').loc[pid].to_numpy(float)
    assert y.shape==(218,8) and len(np.unique(pid))==218
    np.testing.assert_array_equal(totals,y.sum(1))
    return pid,y
def design(s,u,boot):
    # Score bands use half-point cutoffs for continuous predictions.
    prob=np.stack([(boot<9.5).mean(0),((boot>=9.5)&(boot<14.5)).mean(0),(boot>=14.5).mean(0)],1)
    h=np.hstack((prob*(u<=s)[:,None],prob*(u>s)[:,None]))
    np.testing.assert_allclose(h.sum(1),1)
    return h
def fit(s,u,H,t,mode):
    a=H*(u-s)[:,None]
    g=np.stack(list(masks(t).values())).astype(float)
    g/=g.sum(1,keepdims=True)
    best=np.minimum(g@abs(t-s),g@abs(t-u))
    # Smooth |x| to 0.01; epigraph for worst group excess. Fixed small ridge.
    def loss(w):
        err=s+a@w-t
        r=np.hypot(err,.01)
        return g@r-best,(g*(err/r))@a
    def fun(x):
        w=x[:-1]; risk,grad=loss(w)
        return risk[0]+x[-1]+.05*np.mean((w-1)**2),np.r_[grad[0]+.1*(w-1)/len(w),1.]
    def cons(x):
        risk,grad=loss(x[:-1])
        return x[-1]-risk[1:],np.column_stack([-grad[1:],np.ones(3)])
    start=np.ones(a.shape[1])
    if mode=='pooled':
        def pooled(w):
            v,j=fun(np.r_[w,0.])
            return v,j[:-1]
        r=minimize(pooled,start,jac=True,bounds=[(0,1)]*len(start),method='L-BFGS-B',options={'ftol':1.e-11})
        assert r.success,r.message
        return r.x
    r=minimize(fun,np.r_[start,loss(start)[0][1:].max()],jac=True,method='SLSQP',
        bounds=[(0,1)]*len(start)+[(None,None)],options={'ftol':1.e-10,'maxiter':300},
        constraints={'type':'ineq','fun':lambda x:cons(x)[0],'jac':lambda x:cons(x)[1]})
    assert r.success and cons(r.x)[0].min()>-1e-6,r.message
    return r.x[:-1]
def folds(pid,protocol):
    if protocol=='development':
        for seed in SEEDS:
            for k,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(pid)):
                yield seed,k,tr,te
    else:yield 0,0,np.flatnonzero(pid<600),np.flatnonzero(pid>=600)
def run(pid,y,protocol):
    n=len(pid);t=y.sum(1);buf={}
    for seed,k,tr,te in folds(pid,protocol):
        assert not np.intersect1d(tr,te).size
        tag=f'{protocol}_{seed}_{k}.npz'
        with np.load(W/'edaic_head_resampling'/tag) as p,np.load(W/'edaic_overlap_frozen_folds'/tag) as m,np.load(W/'edaic_backbone_resampling'/tag) as b:
            for obj,i,j in [(p,'tr','te'),(m,'train','held'),(b,'tr','te')]:
                np.testing.assert_array_equal(obj[i],tr)
                np.testing.assert_array_equal(obj[j],te)
            np.testing.assert_array_equal(p['train_yt'],t[tr])
            s0=p['prior_oof_total'].clip(0,24);s=p['prior_total'].clip(0,24)
            u0=m['inner'].sum(1).clip(0,24);u=m['total']
            i,o=b['inner'],b['outer']
            np.testing.assert_allclose(s0,i[0].clip(0,24),atol=1e-5)
            np.testing.assert_allclose(s,o[0].clip(0,24),atol=1e-5)
            H0=design(s0,u0,i[1:]);H=design(s,u,o[1:])
            weights={'backbone':0.,'frozen':1.,'half':.5}
            for name in ['pooled','group']:
                weights[name]=H@fit(s0,u0,H0,t[tr],name)
            weights['direction_only']=H.reshape(len(s),2,3).sum(-1)@fit(s0,u0,H0.reshape(len(s0),2,3).sum(-1),t[tr],'group')
            for name,w in weights.items():
                v=s+w*(u-s)
                assert np.all((np.asarray(w)>=-1e-9)&(np.asarray(w)<=1+1e-9))
                q=p['prior_items'].clip(0,3) if name=='backbone' else m['score'][0]
                pred=reconcile(q,v,m['weights'])
                np.testing.assert_allclose(pred.sum(1),v,atol=1.e-9,rtol=0)
                store=buf.setdefault(name,{}).setdefault(seed,np.full((n,8),np.nan))
                assert np.isnan(store[te]).all()
                store[te]=pred
    idx=np.arange(n) if protocol=='development' else np.flatnonzero(pid>=600)
    z={k:np.stack(list(a.values()))[:,idx] for k,a in buf.items()}
    assert all(np.isfinite(a).all() for a in z.values())
    return y[idx],z
def ci(x):
    return np.quantile(np.mean(x[np.random.default_rng(241217).integers(len(x),size=(19999,len(x)))],1),[.025,.975])
def summarize(protocol,y,z):
    t=y.sum(1);groups=masks(t);score={k:q.sum(-1) for k,q in z.items()}
    err={k:abs(s-t) for k,s in score.items()};r=len(err['frozen'])
    np.testing.assert_allclose([err['backbone'].mean(),err['frozen'].mean(),err['frozen'][:,groups[BANDS[1]]].mean()],
        [3.780692817,3.567098951,4.254480837] if r==3 else [4.972716,4.459805,6.364124],atol=2e-6,rtol=0)
    main=[];pairs=[];details=[];diag=[]
    for name,q in z.items():
        a=score[name]
        row=dict(protocol=protocol,arm=name,n=len(y),repeats=r,MAE=err[name].mean(),CCC=ccc_across_rows(t,a).mean(),
            RMSE=np.sqrt(np.mean((a-t)**2,1)).mean(),item_MSE=np.mean((q-y)**2),item_CCC=macro_ccc(y,q))
        for key,g in groups.items():
            row[key+'_MAE']=err[name][:,g].mean()
            for ref in ['backbone','frozen']:
                if name==ref:continue
                gain=(err[ref]-err[name])[:,g]
                v=gain.mean(0)
                lo,hi=ci(v)
                pairs.append(dict(protocol=protocol,group=key,n=len(v),arm=name,vs=ref,MAE_gain=v.mean(),lower95=lo,upper95=hi,
                    improved=(v>1.e-8).sum(),worse=(v< -1.e-8).sum(),positive_repeats=(gain.mean(1)>1.e-8).sum(),repeats=r))
            for j,seed in enumerate(SEEDS if r==3 else [0]):
                details.append(dict(protocol=protocol,arm=name,seed=seed,group=key,n=g.sum(),MAE=err[name][j,g].mean(),
                    bias=(a[j,g]-t[g]).mean(),gain_vs_base=(err['backbone'][j,g]-err[name][j,g]).mean(),
                    gain_vs_frozen=(err['frozen'][j,g]-err[name][j,g]).mean()))
        main.append(row)
    b=score['backbone'];u=score['frozen']
    for key,g in groups.items():
        for band,region in [('<=9',b<=9),('>9 to 14',(b>9)&(b<=14)),('>14',b>14)]:
            k=g[None,:]&region
            if not k.any():continue
            diag.append(dict(protocol=protocol,group=key,initial=band,people_ever=k.any(0).sum(),predictions=k.sum(),repeats=r,
                base_MAE=err['backbone'][k].mean(),frozen_MAE=err['frozen'][k].mean(),gain_contribution=(err['backbone']-err['frozen'])[k].sum()/(r*g.sum())))
    return main,pairs,details,diag
def main():
    pid,y=inputs();out=[[] for _ in range(4)]
    for label in ['development','manual_to_autonomous']:
        yy,z=run(pid,y,label)
        for rows,data in zip(out,summarize(label,yy,z)):rows.extend(data)
    for data,file in zip(out,['表172_分组修正幅度_总分与条目','表173_分组修正幅度_逐人配对区间','表174_分组修正幅度_逐次复核','表175_分组修正幅度_初始预测与误差来源']):
        pd.DataFrame(data).to_csv(O/(file+'.csv'),index=False,encoding='utf-8-sig',float_format='%.9f')
    print(pd.DataFrame(out[0]).drop(columns=['all_MAE','repeats','n']).round(4).to_string(index=False))
    print(pd.DataFrame(out[1]).query('group=="10–14" and arm in ("frozen","group")').round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
