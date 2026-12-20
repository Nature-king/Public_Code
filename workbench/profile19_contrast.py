"""Predefined contrasts at the same updated total. Only the historical three repeats
were used for exploring the choice of template. Check the following without refitting
on external outcomes: fixed half shrinkage, and a tied slope for local evidence
relative to each person's overall evidence and the item-specific training mean.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits
import profile19_study as study
from profile19_study import reconcile, match_projected, O, W
from comparisons import exact_pairs
from edaic_midband_gain import masks

def centered(x):
    return x-x.mean(axis=1,keepdims=True)

def contrast_fit(y,local):
    base=reconcile(np.broadcast_to(y.mean(0),y.shape),y.sum(1),np.ones(8))
    target=centered(y-base)
    x=centered(local)
    center=x.mean(0)
    x=x-center
    scale=2*np.maximum(np.sqrt(np.mean(x*x,axis=(0,1))),1e-6)
    matrix=(x/scale).reshape(-1,4)
    b=lsq_linear(np.vstack([matrix,2*np.eye(4)]),np.r_[target.ravel(),np.zeros(4)],bounds=(0.,np.inf))
    assert b.success
    return center,b.x/scale

def enhanced(y,train,test,flip,total,raw,original,w,mode):
    arms=study.evaluate_fold(y,train,test,flip,total,raw,original,w,'controls')
    mean=arms['mean']
    prior=arms['projected_initial']
    center,slopes=contrast_fit(y,train)
    x=centered(test)-center
    def pred(delta):return reconcile(mean+delta@slopes,total,np.ones(8))
    arms['contrast']=pred(x)
    arms['contrast_reverse']=pred(centered(flip)-center)
    for j in range(1,8):arms['contrast_rotate'+str(j)]=pred(np.roll(x,j,axis=1))
    arms['hybrid']=.5*(arms['contrast']+original)
    arms['hybrid_initial']=.5*(arms['contrast']+prior)
    return arms

def measures(y,predictions):
    return {name:np.square(p-y).mean(-1) for name,p in predictions.items()}

def interval(v,draws):
    return np.quantile(v[draws].mean(1),[.025,.975])

def compare_effects(stage,y,z,seeds):
    error=measures(y,z)
    controls=[('original','projected_initial'),('mean_half','original'),('mean_half','projected_initial'),
      ('mean_half','shrink_initial'),('mean_half','mean'),('mean_half','uniform_half'),
      ('mean_half','affine_half'),('mean_half','smooth_half'),('mean_half','joint_half'),
      ('mean_half','shrink_75'),('mean_half','shrink_25'),('conditional','severity_prior'),
      ('conditional','conditional_off'),('joint_half','prior_half'),('joint_half','original'),
      ('contrast','mean'),('hybrid','original'),('hybrid','mean_half'),('hybrid','hybrid_initial'),
      ('hybrid','mean'),('hybrid','shrink_initial')]
    controls += [('contrast',v) for v in ['original','projected_initial','mean_half','hybrid','joint_half','affine_half','conditional']]
    controls += [('joint_half',v) for v in ['projected_initial','mean_half','initial_half','mean','affine_half']]
    for name,origin,prefix in [('conditional','conditional_off',''),('contrast','mean','contrast_')]:
        for typ,keys in [('polarity',['reverse']),('rotation',['rotate'+str(j) for j in range(1,8)])]:
            left=[];right=[]
            for k in keys:
                p0=z[origin].reshape(-1,8)
                a,b,_=match_projected(p0,z[name].reshape(-1,8),z[prefix+k].reshape(-1,8))
                left.append(((a.reshape(z[name].shape)-y)**2).mean(2))
                right.append(((b.reshape(z[name].shape)-y)**2).mean(2))
            tag=name+'_'+typ
            error[tag+'_true']=np.mean(left,axis=0)
            error[tag+'_control']=np.mean(right,axis=0)
            controls.append((tag+'_true',tag+'_control'))
    rows=[]
    draws=np.random.default_rng(419183).integers(len(y),size=(19999,len(y)),dtype=np.int32)
    for arm,ref in controls:
        g=error[ref]-error[arm]
        v=g.mean(0)
        lo,hi=interval(v,draws)
        rows.append(dict(protocol=stage,arm=arm,reference=ref,n=len(y),repeats=len(seeds),
            item_mse=error[arm].mean(),ref_mse=error[ref].mean(),gain=v.mean(),low95=lo,high95=hi,
            people_better=(v>1.e-9).sum(),people_worse=(v< -1.e-9).sum(),
            positive_repeats=(g.mean(1)>1.e-9).sum(),min_gain=g.mean(1).min(),max_gain=g.mean(1).max()))
    return rows

def run(stage):
    pid,y,local,rev=study.get_inputs(stage)
    index=study.group_rows(stage,pid)
    scores={};pairlist=[]
    for seed,tr,te,inner,base,u,q,b,w in study.load_folds(stage,pid):
        assert np.intersect1d(tr,te).size==0 and tr.max()<218
        arms=enhanced(y[tr],local[tr],local[te],rev[te],u,b,q,w,'controls')
        for name,p in arms.items():
            np.testing.assert_allclose(p.sum(1),u,atol=1.e-8,rtol=0)
            assert p.min()>=-1.e-9 and p.max()<=3.+1.e-9
            buf=scores.setdefault(name,{}).setdefault(seed,np.full_like(y,np.nan))
            assert np.isnan(buf[te]).all()
            buf[te]=p
        # Match by observed total only after all this fold's estimates have been made.
        pairs=exact_pairs(actual=y[te].sum(1),predicted=base,protocol=pid[te]>=600,caliper=3.)
        if len(pairs):
            center,slopes=contrast_fit(y[tr],local[tr])
            for j in range(2):
                person,peer=pairs[:,j],pairs[:,1-j]
                replacement=centered(local[te[peer]])-center
                alt=reconcile(arms['mean'][person]+replacement@slopes,u[person],np.ones(8))
                own,sham,_=match_projected(arms['mean'][person],arms['contrast'][person],alt)
                gain=((sham-y[te[person]])**2-(own-y[te[person]])**2).mean(1)
                if j==0:profit=gain*.5
                else:profit+=gain*.5
            pairlist.extend((seed,v) for v in profit)
    seeds=list(scores['original'])
    z={k:np.stack(list(p.values()))[:,index] for k,p in scores.items()}
    assert all(np.isfinite(v).all() for v in z.values())
    y=y[index]
    metrics=study.summarize(y,{k:v for k,v in z.items() if 'rotate' not in k and 'reverse' not in k})
    metrics.insert(0,'protocol',stage)
    metrics.insert(2,'n',len(y))
    metrics.insert(3,'repeats',len(seeds))
    for band,mask in list(masks(y.sum(1)).items())[1:]:
        metrics[band+'_MSE']=[((z[k][:,mask]-y[mask])**2).mean() for k in metrics.method]
    recovery=compare_effects(stage,y,z,seeds)
    pairs=[]
    for seed in seeds:
        v=np.array([val for s,val in pairlist if s==seed])
        if len(v)<2:continue
        lo,hi=interval(v,np.random.default_rng(6540).integers(len(v),size=(19999,len(v))))
        pairs.append(dict(protocol=stage,seed=seed,n_pairs=len(v),own_gain=v.mean(),low95=lo,high95=hi,
                    better=(v>1e-9).sum(),worse=(v< -1e-9).sum()))
    show=['projected_initial','original','mean','mean_half','shrink_initial','affine_half','joint_half','contrast','hybrid']
    print(metrics[metrics.method.isin(show)][['protocol','method','item_mse','item_mae','item_ccc']].round(6).to_string(index=False),flush=True)
    return metrics,pd.DataFrame(recovery),pd.DataFrame(pairs)
def main(stages):
    study.verify_dp()
    results=[run(stage) for stage in stages]
    for i,name in enumerate(['表189_同总分条目分配_多种对照','表190_同总分条目分配_逐人配对收益','表191_局部证据同分互换_逐次切分']):
        pd.concat([r[i] for r in results],ignore_index=True).to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1:])

