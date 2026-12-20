"""Round 26. Development-only provider plus common metrics for a single system."""
from base25 import *
from freeze25 import check as old_check
from interval23 import prove
from stress25 import protected
from influence25 import measure,EPS,cc,deleted
from brief23 import row,r
from test24 import macro_ccc
from scipy.special import expit,softmax
from guard23 import load_view,fit_kernel,orthogonal_gram
from episodes25 import episodes
T=W/'review26_local';T.mkdir(exist_ok=True)
SUB=[0,3,6];OTH=[0,1,2,4,5,6,7]
@lru_cache(None)
def data26(tag):
    assert tag in DEV
    d=dev(tag)
    def fromnp(path):
        with np.load(path) as z:return dict(z)
    d.arm24=fromnp(R/f'profile_{tag}.npz')
    d.arm25=fromnp(S/f'profile_{tag}.npz')
    d.later=fromnp(S/f'development_candidate_{tag}.npz')
    d.z25=d.later['combined'].sum(-1)
    d.wide=d.later['locked'].sum(-1)
    np.testing.assert_allclose(d.later['primary'],d.orig,atol=1e-8)
    np.testing.assert_allclose(d.later['previous'].sum(-1),d.score24,atol=1e-7)
    for f in d.folds:
        f.auto=d.auto[f.row];f.train_auto=d.pid[f.tr]>=600
        f.a24={k:v[f.rep,f.row] for k,v in d.arm24.items()}
        f.a25={k:v[f.rep,f.row] for k,v in d.arm25.items()}
        f.z25=d.z25[f.rep,f.row];f.wide=d.wide[f.rep,f.row]
        assert not np.intersect1d(f.te,f.tr).size
    return d
def eight(f,b):
    p=f.ref.copy();p[:,SUB]=b
    np.testing.assert_allclose(p.sum(1),f.u,atol=1e-8,rtol=0)
    return p
def lock(f,z):
    return protected(z,f.u,f.v24)
def checkscore(d,u):
    guard(d.total,u);guard(d.score24,u)
def checkitems(x,total):
    np.testing.assert_allclose(x.sum(-1),total,atol=1e-7,rtol=0)
    assert np.isfinite(x).all() and x.min()>=-1e-8 and x.max()<=3+1e-8
def scorecard(d,reg):
    out=[];y=d.Y.sum(1)
    for mode,g in groups24(d):
        a=y[g];b=d.score24[:,g];m=(a>=10)&(a<=14)
        for k,z in reg.items():
            t=z[:,g];v=abs(a-b)-abs(a-t);avg=v.mean(0)
            gain=ccc(a,t)-ccc(a,b)
            lm=(avg.sum()-avg)/(len(avg)-1);lc=loo(y,z,g)-loo(y,d.score24,g)
            previous=abs(a-d.total[:,g])-abs(a-t)
            pos=avg.clip(0)
            p=(avg>EPS)
            out.append(dict(stage=d.stage,mode=mode,arm=k,n=len(a),repeats=d.reps,
                MAE=abs(a-t).mean(),RMSE=np.sqrt(((a-t)**2).mean(1)).mean(),CCC=ccc(a,t).mean(),
                mae_gain=avg.mean(),ccc_gain=gain.mean(),loo_mae=lm.min(),loo_ccc=lc.min(),
                both=((gain>EPS)&(v.mean(1)>EPS)).sum(),loo_joint=((lm>EPS)&(lc>EPS)).sum(),
                helped=p.sum(),harmed=(avg< -EPS).sum(),changed_01=(abs(b-t).mean(0)>=.1-1.e-9).sum(),
                largest_share=pos.max()/max(EPS,pos.sum()),positive_n=pos.sum()**2/max(1.e-12,pos@pos),
                top2_removed=(avg.sum()-np.sort(avg)[-2:].sum())/(len(a)-2),low=v[:,a<=4].mean(),outer=v[:,~m].mean(),
                middle=v[:,m].mean(),mid_loss=(v[:,m]<-EPS).sum(),vs_original=previous.mean(),vs_original_ccc=(ccc(a,t)-ccc(a,d.total[:,g])).mean()))
    return pd.DataFrame(out)
def floats(a):return a.round(6).to_string(index=False)
