"""Development-only test of residual eight-output ridge for frozen interview vectors.

Fixed before inspect: primary uses the equal average of ClinicalBERT and BGE unit
Gram matrices, penalty four diagonal units. Comparators use either view alone.
The three held anchors are train-mean projected, projected relative evidence, and
75% template with 25% prior directional output. Training residuals use inner
five-fold estimates of each anchor and are centered across the eight outcomes.
Only predictions on the original 3 x 5 development folds are evaluated.
Motivation: interview text embedding residuals with correlated multi-output targets.
The same kernel solves all centered responses. Output relationships are imposed
only through the zero-sum residual and final bounded projection.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from profile19_model import RelativeProfile, centered, reconcile
from edaic_midband_gain import inputs, SEEDS, W, O
from comparisons import macro_ccc, ccc_across_rows, match_projected
from directional import blend_margins, evidence_features

PENALTY=4.
ANCHORS=('template','relative','shrink75')
def ordered(array,name,pids):
    order={int(p):i for i,p in enumerate(array['pids'])}
    return array[name][[order[int(p)] for p in pids]].astype(float)

def development_evidence(pid):
    with np.load(W/'dual_polarity/posterior_inputs.npz',allow_pickle=False) as p:
        index={int(v):i for i,v in enumerate(p['pids'])}
        ids=[index[int(v)] for v in pid]
        n=int(p['real_rows'])
        budget=int(p['budget'])
        assert n==len(index)*8*6
        def read(name):
            return p[name][:n].reshape(len(index),8,6,-1)[ids]
        probs=.5*(read('positive')+read('paraphrase'))
        full=probs[...,1]-probs[...,0]
    with np.load(W/'edaic_target_context_attribution/development_directions.npz') as a:
        np.testing.assert_array_equal(pid,a['ids'])
        assert budget==int(a['budget'])
        turns=a['turns']
        focal=a['target'].reshape(turns.shape)
        other=a['neighbors'].reshape(turns.shape)
    return evidence_features(blend_margins(full,focal,other),turns)[1].astype(float)

def matrices(pid):
    result={}
    for name,cache,field in [('clinical','edaic_clinical','GPc'),('bge','edaic_large','GP')]:
        with np.load(W/'ext_cache'/(cache+'.npz')) as a:
            result[name]=ordered(a,field,pid)
        assert np.isfinite(result[name]).all()
    return result

def unit_gram(text,tr,te):
    transformed=StandardScaler().fit(text[tr]).transform(text[np.r_[tr,te]])
    transformed/=np.maximum(np.linalg.norm(transformed,axis=1,keepdims=True),1.e-9)
    transformed-=transformed[:len(tr)].mean(0)
    return transformed@transformed[:len(tr)].T

def predict_anchors(ytrain,train_signals,held_signals,held_old):
    total=held_old.sum(1).clip(0,24)
    model=RelativeProfile.fit(ytrain,train_signals)
    template=reconcile(np.broadcast_to(model.template,held_old.shape),total,np.ones(8))
    rel=model.predict(total,held_signals)
    return dict(template=template,relative=rel,shrink75=.75*template+.25*held_old)

def training_residuals(y,x,inner):
    residual={k:np.full_like(y,np.nan) for k in ANCHORS}
    for fit,ev in KFold(n_splits=5,shuffle=True,random_state=42).split(y):
        preds=predict_anchors(y[fit],x[fit],x[ev],inner[ev])
        for k,v in preds.items():
            residual[k][ev]=centered(y[ev]-v)
    joint=np.column_stack([residual[k] for k in ANCHORS])
    assert np.isfinite(joint).all()
    # Zero signal maps to zero correction. Keep column means in the anchors.
    return joint-joint.mean(0)

def adjusted(anchor,d):
    if not np.any(d):
        return anchor.copy()
    return reconcile(anchor+d,anchor.sum(1).clip(0,24),np.ones(8))

def donors(u,mode):
    # All equally weighted, distinct within-fold donors from same interview
    # mode within 3 predicted points. No held outcomes inform donor selection.
    eligible=(mode[:,None]==mode)&(abs(u[:,None]-u)<=3.)
    np.fill_diagonal(eligible,False)
    return np.where(eligible)

def compare_donors(anchor,delta,own,y,src,dst):
    p=anchor[src]
    null=adjusted(p,delta[dst])
    actual,changed,_=match_projected(p,own[src],null)
    norm_gain=np.mean((changed-y[src])**2-(actual-y[src])**2,1)
    donor_counts=np.bincount(src,minlength=len(y))
    gain=np.bincount(src,weights=norm_gain,minlength=len(y))
    return np.divide(gain,donor_counts,out=np.full(len(y),np.nan),where=donor_counts>0)

def gcv_changes(K,residues):
    """Sensitivity to regularization after inspecting the fixed penalty.
    Golub, Heath & Wahba (1979), doi:10.1080/00401706.1979.10489751.
    Train-fold GCV is a tuning criterion on centered response vectors. It
    is not an independent estimate of performance of the complete system.
    """
    n=len(residues)
    values,axes=np.linalg.eigh(K[:n])
    values=values.clip(0)
    candidates=np.r_[np.inf,2.**np.arange(10,-5,-1)]
    leverages=values[None,:]/(candidates[:,None]+values[None,:])
    denominator=(1-(1+leverages.sum(1))/n)**2
    selected=[]
    increments=[]
    for y in np.split(residues,3,axis=1):
        coords=axes.T@y
        power=np.sum(coords**2,1)
        risk=((1-leverages)**2@power)/denominator
        lam=candidates[risk.argmin()]
        increment=K[n:]@axes@(coords/(values[:,None]+lam))
        increments.append(increment)
        selected.append(lam)
    return np.column_stack(increments),selected

def run():
    pid,y=inputs()
    matrices_by_name=matrices(pid)
    x=development_evidence(pid)
    z={}
    donor={}
    selected={}
    total=np.full((3,len(pid)),np.nan)
    for r,seed in enumerate(SEEDS):
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(pid)):
            tag=f'development_{seed}_{fold}.npz'
            with np.load(W/'edaic_overlap_frozen_folds'/tag) as store:
                np.testing.assert_array_equal(tr,store['train'])
                np.testing.assert_array_equal(te,store['held'])
                inner,old,u=store['inner'],store['score'][0],store['total']
            assert not np.intersect1d(tr,te).size
            np.testing.assert_allclose(old.sum(1),u,atol=1.e-9,rtol=0)
            total[r,te]=u
            anchors=predict_anchors(y[tr],x[tr],x[te],old)
            residues=training_residuals(y[tr],x[tr],inner)
            gram={k:unit_gram(v,tr,te) for k,v in matrices_by_name.items()}
            gram['joint']=.5*(gram['clinical']+gram['bge'])
            rows=dict(old=old,**anchors)
            source,dest=donors(u,pid[te]>=600)
            for view,K in gram.items():
                n=len(tr)
                H=solve(K[:n]+PENALTY*np.eye(n),residues,assume_a='pos')
                conditional,choices=gcv_changes(K,residues)
                for suffix,sigma,penalties in [('',K[n:]@H,[PENALTY]*3),('GCV',conditional,choices)]:
                    for k,d,lam in zip(ANCHORS,np.split(sigma,3,axis=1),penalties):
                        label=k+'_'+view+suffix
                        selected.setdefault(label,[]).append(lam)
                        np.testing.assert_allclose(d.sum(1),0.,atol=1.e-10)
                        rows[label]=adjusted(anchors[k],d)
                        rows[label+'_rotate']=adjusted(anchors[k],np.roll(d,1,axis=1))
                        effect=compare_donors(anchors[k],d,rows[label],y[te],source,dest)
                        donor.setdefault(label,np.full((3,len(pid)),np.nan))[r,te]=effect
            for label,p in rows.items():
                assert p.min()>=0. and p.max()<=3 and np.isfinite(p).all()
                np.testing.assert_allclose(p.sum(1),u,atol=1.e-9,rtol=0)
                out=z.setdefault(label,np.full((3,len(pid),8),np.nan))
                assert np.isnan(out[r,te]).all()
                out[r,te]=p
    assert all(np.isfinite(arr).all() for arr in z.values())
    return y,z,donor,total,selected

def interval(d,draws):
    lo,hi=np.quantile(d[draws].mean(1),[.025,.975])
    return d.mean(),lo,hi

def summarize(y,z,donor,total,selected):
    g=np.random.default_rng(205014)
    ref=pd.read_csv(next(O.glob('表219_*.csv')))
    draws=g.integers(len(y),size=(19999,len(y)),dtype=np.int32)
    loss={};mae={};metric=[];comparisons=[];placebo=[]
    for label,p in z.items():
        loss[label]=np.mean((p-y)**2,2)
        mae[label]=np.mean(abs(p-y),2)
        rec=dict(arm=label,n=len(y),repeats=3,item_MSE=loss[label].mean(),item_MAE=mae[label].mean(),
            item_CCC=macro_ccc(y,p),total_MAE=abs(total-y.sum(1)).mean(),
            total_CCC=ccc_across_rows(y.sum(1),total).mean(),max_total_diff=abs(p.sum(2)-total).max())
        if label in ('old',*ANCHORS):
            row=ref.query('group=="original" and method==@label').iloc[0]
            np.testing.assert_allclose([rec['item_MSE'],rec['item_MAE'],rec['item_CCC']],[row.mse,row.mae,row.item_ccc],atol=1.e-8,rtol=0)
        rec.update({f'MSE_{seed}':loss[label][j].mean() for j,seed in enumerate(SEEDS)})
        key=label.removesuffix('_rotate')
        if key in selected:
            penalties=selected[key]
            assert len(penalties)==15
            rec.update(zero_folds=np.isinf(penalties).sum(),median_penalty=np.median(penalties),
                       penalties_seed_fold_order=' '.join(f'{w:g}' for w in penalties))
        metric.append(rec)
    for label,values in donor.items():
        source,view=label.split('_')
        targets=[*ANCHORS,label+'_rotate']
        if source!='template':targets+=['template_'+view]
        for base in targets:
            result=dict(arm=label,reference=base,people=len(y),draws=len(draws))
            for col,x in [('MSE',loss),('MAE',mae)]:
                d=x[base]-x[label]
                d_mean=d.mean(0)
                gain,lo,hi=interval(d_mean,draws)
                result.update({col+'_gain':gain,col+'_lo':lo,col+'_hi':hi,col+'_positive_repeats':(d.mean(1)>1.e-10).sum(),
                               col+'_better_people':(d_mean>1.e-10).sum(),col+'_worse_people':(d_mean< -1.e-10).sum()})
            comparisons.append(result)
        eligible=np.isfinite(values).sum(0)
        d=np.nansum(values,0)[eligible>0]/eligible[eligible>0]
        sample=np.random.default_rng(205014).integers(len(d),size=(19999,len(d)),dtype=np.int32)
        gain,low,high=interval(d,sample)
        placebo.append(dict(arm=label,ref='other_interview_same_mode_predicted_gap_at_most_3',people=len(d),
            repeat_people=eligible.sum(),paired_MSE_gain=gain,low=low,high=high,
            repeats_favoring_own=(np.nanmean(values,1)>1.e-10).sum(),better=(d>1.e-10).sum(),worse=(d< -1.e-10).sum(),
            note='Same mode and predicted score proximity only. Participant bootstrap conditional on reused donors.'))
    for data,title in [(metric,'表250_个人访谈向量条目回归_三次五折指标'),
                       (comparisons,'表251_个人访谈向量条目回归_强基线及配对区间'),
                       (placebo,'表252_个人访谈向量条目回归_访谈方式及预测分数匹配互换')]:
        pd.DataFrame(data).to_csv(O/(title+'.csv'),encoding='utf-8-sig',index=False,float_format='%.12g')
    print(pd.DataFrame(metric).query('arm in ["template_jointGCV","relative_jointGCV","shrink75_jointGCV","shrink75_bgeGCV","shrink75_clinicalGCV"]')[['arm','zero_folds','item_MSE']].round(6).to_string(index=False))
    print(pd.DataFrame(comparisons).query('arm in ["template_joint","relative_joint","relative_jointGCV"] and reference in ["relative","template"]')[['arm','MSE_gain','MSE_lo','MSE_hi','MSE_positive_repeats']].round(7).to_string(index=False))
    print(pd.DataFrame(placebo)[['arm','people','paired_MSE_gain','low','high']].round(7).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):
        summarize(*run())
