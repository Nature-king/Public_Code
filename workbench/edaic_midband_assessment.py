"""Post-selection evaluation, participant-level paired uncertainty; never count repeats as new subjects."""
from edaic_midband_gain import *
from edaic_midband_locked import FRESH,clinical,predict
from itertools import product
import hashlib
D=W/'edaic_midband_newfolds'
A='development';B='manual_to_autonomous';C='additional_seeds';F='official_retrospective'
def loader(label,pid):
    if label in (A,B):
        for seed,k,tr,te in folds(pid,label):
            tag=f'{label}_{seed}_{k}.npz'
            with np.load(W/'edaic_head_resampling'/tag) as a,np.load(W/'edaic_overlap_frozen_folds'/tag) as m:
                for f,i,j in [(a,'tr','te'),(m,'train','held')]:
                    np.testing.assert_array_equal(f[i],tr);np.testing.assert_array_equal(f[j],te)
                yield seed,tr,te,m['inner'].sum(1),a['prior_total'].clip(0,24),m['total'],m['score'][0],a['prior_items'].clip(0,3),m['weights']
    else:
        look={int(i):j for j,i in enumerate(pid)}
        for seed,k in (product(FRESH,range(5)) if label==C else [(-1,0)]):
            with np.load(D/f'cv_{seed}_{k}.npz') as f:
                tr,te=[np.array([look[int(i)] for i in f[v]]) for v in ['train_pid','held_pid']]
                if label==C:
                    a,b=list(KFold(5,shuffle=True,random_state=seed).split(pid))[k]
                    np.testing.assert_array_equal(tr,a);np.testing.assert_array_equal(te,b)
                else:
                    np.testing.assert_array_equal(tr,np.arange(218))
                    np.testing.assert_array_equal(te,np.arange(218,274))
                yield seed,tr,te,f['u0'],f['s'],f['u'],f['q'],f['b'],f['w']
def evaluate(label):
    pid,y=inputs()
    if label==F:
        with np.load(W/'ext_cache/edaic_m3.npz',allow_pickle=False) as f:
            ix=f['split']=='test';pid=np.r_[pid,f['pids'][ix].astype(int)]
        f=pd.read_csv('F:/dataset/AVEC2019-EDAIC/labels/detailed_lables.csv',usecols=lambda k:k=='Participant' or k.startswith('PHQ8_'))
        y=f.set_index('Participant').loc[pid].to_numpy(float)
    x=clinical(pid);t=y.sum(1);out={};held={}
    for seed,tr,te,u0,s,u,items,raw,w in loader(label,pid):
        assert len(np.intersect1d(tr,te))==0 and tr.max()<218
        r=predict(x[tr],x[te],t[tr],u0,s,u)
        held.setdefault(seed,[]).extend(te)
        for a,v in r.items():
            q=reconcile(raw if a=='backbone' else items,v,w)
            np.testing.assert_allclose(q.sum(1),v,atol=1e-9,rtol=0)
            assert q.min()>=0 and q.max()<=3
            z=out.setdefault(a,{}).setdefault(seed,np.full((len(y),8),np.nan))
            assert np.isnan(z[te]).all()
            z[te]=q
    ix=np.arange(218) if label in (A,C) else (np.flatnonzero(pid>=600) if label==B else np.arange(218,274))
    for v in held.values():np.testing.assert_array_equal(np.sort(v),ix)
    z={q:np.stack(list(v.values()))[:,ix] for q,v in out.items()}
    assert all(np.isfinite(q).all() for q in z.values())
    return y[ix],z,list(held)
def metrics(label,y,z,seeds):
    t=y.sum(1);g=masks(t);r=len(seeds)
    a={k:v.sum(-1) for k,v in z.items()}
    err={k:abs(v-t) for k,v in a.items()}
    allrows=[];dif=[];splits=[]
    for k,v in a.items():
        for ix,seed in enumerate(seeds):
            e=err[k][ix];m=z[k][ix]
            row=dict(protocol=label,arm=k,seed=seed,n=len(t),MAE=e.mean(),CCC=ccc_across_rows(t,v[ix]),RMSE=np.sqrt(np.mean((v[ix]-t)**2)),
              item_MSE=np.mean((m-y)**2),item_CCC=macro_ccc(y,m[None]))
            row.update({b+'_MAE':e[mask].mean() for b,mask in list(g.items())[1:]})
            splits.append(row)
        avg=pd.DataFrame(splits[-r:]).mean(numeric_only=True).drop(['seed','n']).to_dict()
        allrows.append(dict(protocol=label,arm=k,n=len(t),repeats=r,**avg))
    for ref in ['backbone','frozen','limit','unweighted','without_limit']:
        for band,mask in g.items():
            d=(err[ref]-err['candidate'])[:,mask]
            loss=d.mean(0);n=len(loss)
            low,high=ci(loss)
            loo=(loss.sum()-loss)/(n-1)
            dif.append(dict(protocol=label,arm='candidate',ref=ref,metric='MAE reduction',group=band,n=n,
                estimate=loss.mean(),lower95=low,upper95=high,better=(loss>1e-8).sum(),worse=(loss< -1e-8).sum(),
                repeats_better=(d.mean(1)>1.e-8).sum(),repeats=r,delete1_low=loo.min(),delete1_high=loo.max()))
    indices=np.random.default_rng(241217).integers(len(t),size=(19999,len(t)))
    dc=np.concatenate([(ccc_across_rows(t[b],a['candidate'][:,b])-ccc_across_rows(t[b],a['frozen'][:,b])).mean(0) for b in np.array_split(indices,64)])
    diff=ccc_across_rows(t,a['candidate'])-ccc_across_rows(t,a['frozen'])
    dif.append(dict(protocol=label,arm='candidate',ref='frozen',metric='CCC increase',group='all',n=len(t),estimate=diff.mean(),
        lower95=np.quantile(dc,.025),upper95=np.quantile(dc,.975),repeats_better=sum(diff>0),repeats=r))
    return allrows,dif,splits
def run(labels):
    out=[[],[],[]]
    for label in labels:
        y,z,seeds=evaluate(label)
        for dest,v in zip(out,metrics(label,y,z,seeds)):dest.extend(v)
    return tuple(pd.DataFrame(u) for u in out)
def show(a,b,s):
    print(a.query('arm in ["backbone","frozen","candidate"]').drop(columns=['repeats','n']).round(5).to_string(index=False))
    print(b.query('group=="10–14" and ref in ["frozen","backbone"]').drop(columns=['group','arm','metric']).round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        labels=[A,C,B]+([F] if '--retrospective' in sys.argv else [])
        results=run(labels);show(*results)
        for data,f in zip(results,['表185_临床文本残差与上调限制_主结果及消融','表186_临床文本残差与上调限制_配对区间与影响诊断','表187_临床文本残差与上调限制_逐次复核']):
            data.to_csv(O/(f+'.csv'),encoding='utf-8-sig',index=False,float_format='%.9f')
