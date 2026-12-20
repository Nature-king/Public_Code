"""Post-hoc transfer audit for CMDC, 43 multimodal and 33 text-only interviews.

Fixed primary rule before running: shrink the transferred global item contrasts to the
Euclidean ball whose radius equals the pooled local update length, then add that update
and project. Source labels only. Both CMDC groups are reused from prior exploration.
The comparison with constant shrinkage uses the other group's predicted contrasts.
The sensitivity variant uses diagonal scale matching with equal source/reference
variance shrinkage. No model selection. Reproduces the frozen table 158 comparisons.

Motivations: https://otext.robjhyndman.com/publications/hierarchical-geometry/
https://doi.org/10.1016/0169-2070(90)90028-A
https://ojs.aaai.org/index.php/AAAI/article/view/10306
"""
from pathlib import Path
import sys
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits
W = Path(__file__).resolve().parent
sys.path.insert(0, str(W.parent / "Public_Code"))
from directional import reconcile
from comparisons import exact_pairs, match_projected

OUT = W.parent / 'paper' / '图' / 'CMPB定稿' / '表' / '探索性分析'
SEED = 190619
DRAWS = 4999
PRIMARY = 'norm_cap'
CONTROLS = ['prior', 'original', 'equal', 'pooled', 'equal_pooled', 'cap_only', 'reference_cap']
def read_table(i):
    return pd.read_csv(next(OUT.glob(f'表{i}_*.csv')))
def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig',float_format='%.10f')

def centered(a):
    return a - a.mean(1,keepdims=True)
def source_fit(f):
    # Same source-fold residuals and coefficient penalty as cmdc_residual_fit.py.
    z = centered(f['frozen_l'][:218].astype(float))
    z -= z.mean(0)
    sd = np.maximum(np.sqrt(np.mean(z**2,axis=(0,1))),1.e-8)
    q = reconcile(f['oofq'].clip(0,3),f['oofs'].clip(0,24),f['frozen_TAV_w'])
    y = centered(f['train_y'] - q)
    fit = lsq_linear(np.vstack([(z/(2*sd)).reshape(-1,4),2*np.eye(4)]),
                     np.r_[y.ravel(),np.zeros(4)],bounds=(0.,np.inf))
    assert fit.success
    return fit.x/(2*sd),sd
def target_labels(f):
    with np.load(W/'shared_phq_cross_cohort'/'target_features.npz') as t:
        order = {p:i for i,p in enumerate(t['pids'].astype(str))}
        ids = [order[p] for p in f['refs']]
        assert not t['duplicate'][ids].any() and len(set(ids))==33
        assert not np.intersect1d(f['ids'],f['refs']).size
        return np.vstack([f['y'],t['items'][ids].astype(float)])
def project(q, s, weights=1.):
    # Bounded exact-sum projection, vectorized over the paired bootstrap samples.
    if np.isscalar(weights) and weights == 1.:
        flat=q.reshape(-1,8)
        target=s.reshape(-1)
        valid=(flat.min(1)>=0)&(flat.max(1)<=3)&(abs(flat.sum(1)-target)<1.e-12)
        out=flat.copy()
        if not np.all(valid):
            out[~valid]=project(flat[~valid],target[~valid],np.ones(8))
        return out.reshape(q.shape)
    low = (-q/weights).min(-1)
    high = ((3.-q)/weights).max(-1)
    for _ in range(47):
        c = (low+high)/2
        right = (q+c[...,None]*weights).clip(0,3).sum(-1)<s
        low = np.where(right,c,low)
        high = np.where(right,high,c)
    return (q+((low+high)/2)[...,None]*weights).clip(0,3)
def shrink(p,u,d):
    a = np.linalg.norm(p-u,axis=-1,keepdims=True)
    b = np.linalg.norm(d,axis=-1,keepdims=True)
    return np.minimum(1.,b/np.maximum(1.e-10,a))
def evaluate_predictions(f,train_fit,modality,te,ref,w):
    # No CMDC outcomes enter this function. The reference set has original text
    # embeddings and mean-masked missing acquisition modalities for TAV.
    prefix='frozen_'+modality+'_'
    t = f[prefix+'s']
    q = f[prefix+'q']
    upd = f[prefix+'update']
    shift = t[43:].mean()-w@t[ref]
    s = (t[te][None,:]+shift[:,None]).clip(0,24)
    origin = q[43:].mean(0)-w@q[ref]
    prior = project((q[te]+origin[:,None]).clip(0,3),s,f[prefix+'w'])
    ref_total = (t[ref][None,:]+shift[:,None]).clip(0,24)
    ref_prior = project((q[ref]+origin[:,None]).clip(0,3),ref_total,f[prefix+'w'])
    old_change = upd[te]+f[prefix+'mu']-(w@upd[ref])[:,None]
    original = project((q[te]+origin[:,None]+old_change).clip(0,3),s,f[prefix+'w'])
    u = np.broadcast_to(s[...,None]/8.,prior.shape)
    beta,source_sd = train_fit
    g = centered(f['frozen_l'][218:].astype(float))
    ref_mean = np.einsum('bn,nij->bij',w,g[ref])
    pooled = g@beta
    d = pooled[te]-(ref_mean@beta)[:,None]
    a = shrink(prior,u,d)
    a_ref = shrink(ref_prior,ref_total[...,None]/8.,pooled[ref]-(ref_mean@beta)[:,None])
    avg = np.sum(w*a_ref[...,0],axis=1)
    center = u+a*(prior-u)
    # Sensitivity: stabilize per-channel reference variances with source variances.
    moment = w @ (g[ref]**2).mean(1)
    var = np.maximum(0.,moment-(ref_mean**2).mean(1))
    scales = source_sd/np.sqrt(.5*source_sd**2+.5*var)
    delta_scale = np.einsum('nij,bj->bni',g[te],scales*beta)-np.einsum('bij,bj->bi',ref_mean,scales*beta)[:,None]
    scaled_center = u+shrink(prior,u,delta_scale)*(prior-u)
    predictions = dict(prior=prior,original=original,equal=u,cap_only=center,
        reference_cap=project(u+avg[:,None,None]*(prior-u)+d,s),
        reference_cap_only=u+avg[:,None,None]*(prior-u),
        half_only=(u+prior)*.5,half_pooled=project(.5*(u+prior)+d,s),
        pooled=project(prior+d,s),equal_pooled=project(u+d,s),norm_cap=project(center+d,s),
        diag_cap=project(scaled_center+delta_scale,s))
    for v in predictions.values():
        assert np.max(abs(v.sum(-1)-s))<2.e-8 and v.min()>=-1.e-8 and v.max()<=3+1.e-8
    return predictions,s,d,a,avg
def stats(a):
    lo,hi = np.quantile(a[1:],[.025,.975])
    return dict(gain=a[0],ci_low=lo,ci_high=hi)
def packed(results,scenario):
    rows = []
    for key,base in [(PRIMARY,k) for k in CONTROLS]+[('diag_cap',PRIMARY),('diag_cap','prior'),('pooled','prior'),('equal_pooled','equal'),
        ('norm_cap','half_pooled'),('reference_cap','reference_cap_only'),
        ('reference_cap','equal'),('reference_cap','prior'),('reference_cap','pooled'),
        ('half_pooled','half_only'),('half_pooled','equal'),('half_pooled','prior')]:
        row=dict(scenario=scenario,method=key,control=base,draws=DRAWS)
        for j,metric in enumerate(['MSE','MAE']):
            x=results[key][:,j]
            y=results[base][:,j]
            row[metric]=x[0]
            row['control_'+metric]=y[0]
            row.update({metric+'_'+k:v for k,v in stats(y-x).items()})
        rows.append(row)
    return rows
def swap_summary(scenario,pred,s,y,d):
    rows=[]
    for caliper in (3.,1.5):
        pairs=exact_pairs(y.sum(1),s,np.zeros(len(y)),caliper)
        ix=pairs.ravel()
        jx=pairs[:,::-1].ravel()
        assert np.array_equal(y[ix].sum(1),y[jx].sum(1))
        n=len(pairs)
        boot=np.random.default_rng(SEED).integers(n,size=(19999,n))
        sign_grid=np.array(list(product((-1,1),repeat=n))) if n<=16 else None
        for name,base in [('pooled','prior'),('equal_pooled','equal'),('reference_cap','reference_cap_only'),('half_pooled','half_only'),(PRIMARY,'cap_only')]:
            # Hold receiver-specific magnitude-based shrinkage fixed in the matched swaps.
            # Test only local direction at equal displacement from the same center.
            anchor=pred[base][ix]
            true=pred[name][ix]
            peer=reconcile(anchor+d[jx],s[ix],np.ones(8))
            left,right,r=match_projected(anchor,true,peer)
            gain=((right-y[ix])**2-(left-y[ix])**2).reshape(n,16).mean(1)
            interaction=((left-right)*(y[ix]-y[jx])).reshape(n,16).mean(1)
            row=dict(scenario=scenario,method=name,caliper=caliper,pairs=n,
                     different_targets=np.any(y[pairs[:,0]]!=y[pairs[:,1]],axis=1).sum(),
                     better=(gain>1.e-9).sum(),worse=(gain< -1.e-9).sum(),tied=(abs(gain)<=1.e-9).sum(),
                     own_mse=np.mean((left-y[ix])**2),other_mse=np.mean((right-y[ix])**2),radius=r.mean())
            for key,values in [('swap',gain),('interaction',interaction)]:
                row.update({key+'_'+k:v for k,v in stats(np.r_[values.mean(),values[boot].mean(1)]).items()})
                if sign_grid is not None:
                    row[key+'_paired_signflip']=np.mean(abs(sign_grid@values)>=abs(values.sum())-1.e-10)
            rows.append(row)
    return rows
def audit():
    rng=np.random.default_rng(SEED)
    def draws(n):
        samples=rng.integers(n,size=(DRAWS+1,n))
        samples[0]=np.arange(n)
        weights=np.stack([np.bincount(s,minlength=n) for s in samples])/n
        return samples,weights
    ia,wa=draws(43)
    ib,wb=draws(33)
    a=np.arange(43)
    b=np.arange(43,76)
    rows=[]; matched=[]; diagnostics=[]; results={}
    check=read_table(158)
    with np.load(W/'cmdc_residual_cache_local.npz') as file:
        f={k:file[k] for k in file.files}
    fit=source_fit(f)
    y=target_labels(f)
    assert y.shape==(76,8) and np.isfinite(y).all()
    for scenario,mod,te,ref,w,ix in [('TAV43','TAV',a,b,wb,ia),('T43','T',a,b,wb,ia),('T33','T',b,a,wa,ib)]:
        chunks=[]
        for j in range(0,DRAWS+1,250):
            wr=w[j:j+250];ev=ix[j:j+250]
            pred,s,delta,alpha,avg=evaluate_predictions(f,fit,mod,te,ref,wr)
            block={}
            for key,v in pred.items():
                err=(v-y[te])[np.arange(len(wr))[:,None],ev]
                block[key]=np.column_stack([(err**2).mean((1,2)),abs(err).mean((1,2))])
            if j==0:
                first={k:v[0] for k,v in pred.items()}
                matched.extend(swap_summary(scenario,first,s[0],y[te],delta[0]))
                for key,v in first.items():
                    diff=((first['prior']-y[te])**2-(v-y[te])**2).mean(1)
                    diagnostics.append(dict(scenario=scenario,method=key,n=len(te),ref=len(ref),
                        cap_weight_mean=alpha[0].mean(),ref_constant=avg[0],prior_better=(diff< -1e-9).sum(),
                        method_better=(diff>1e-9).sum(),tied=(abs(diff)<=1.e-9).sum(),
                        max_sum_error=abs(v.sum(1)-s[0]).max(),total_MAE=abs(s[0]-y[te].sum(1)).mean()))
                for name,k in [('original','original'),('profile','pooled')]:
                    old=check.query("model=='frozen' and scenario==@scenario and arm==@name").iloc[0]
                    np.testing.assert_allclose(block[k][0],[old.MSE,old.MAE],atol=1.e-8,rtol=0.)
            chunks.append(block)
        results[scenario]={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
        rows.extend(packed(results[scenario],scenario))
        print(scenario,'complete',flush=True)
    both={k:(43*results['T43'][k]+33*results['T33'][k])/76 for k in results['T43']}
    rows.extend(packed(both,'T76'))
    paired=[]
    for key in both:
        row=dict(method=key, n=43, contrast='T43 minus TAV43',draws=DRAWS)
        for j,metric in enumerate(['MSE','MAE']):
            x=results['TAV43'][key][:,j]
            z=results['T43'][key][:,j]
            row[metric]=x[0]
            row['text_'+metric]=z[0]
            row.update({metric+'_'+k:v for k,v in stats(z-x).items()})
        paired.append(row)
    save(paired,'表203_CMDC同一受访者_三模态与文本整体差异')
    save(rows,'表200_CMDC固定总分条目收缩_双组重采样')
    save(matched,'表201_CMDC固定总分条目收缩_同分等幅互换')
    save(diagnostics,'表202_CMDC固定总分条目收缩_逐人方向和总分核验')
    print(pd.DataFrame(rows).query("method=='norm_cap' and scenario!='T43'")[['scenario','control','MSE','MSE_gain','MSE_ci_low','MSE_ci_high','MAE','MAE_gain']].round(5).to_string(index=False))
    print(pd.DataFrame(matched).query("caliper==3")[['scenario','method','pairs','swap_gain','swap_ci_low','swap_ci_high','swap_paired_signflip']].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):audit()

