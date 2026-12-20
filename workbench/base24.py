"""Stage 24. Private cache, unchanged clinical benchmark and folds from stage 23."""
from base23 import *
from match23 import pool_features,meta,nuisance,residual
from fixed23 import pair,difference,contrast_matrix
from guard23 import features_for,ordinal,regression,fit_kernel,views,protect,consensus
from hashlib import sha256
import sys,json,pickle,os
R=W/'review24_local';R.mkdir(exist_ok=True)
DEV=('original','interview','extra')
AUTO=600
@lru_cache(None)
def data(tag):
    assert tag in DEV
    f=R/(tag+'.bin')
    if f.exists():
        with open(f,'rb') as h:d=pickle.load(h)
    else:
        d=dataset(tag)
        d.orig=stack_output(d,lambda g:dict(b=g.q))['b']
        with np.load(C/f'endpoints_{tag}.npz') as z:
            d.p=z['profile23_only']
            np.testing.assert_allclose(z['primary'],d.orig,rtol=0,atol=1e-8)
        with np.load(C/f'totals_{tag}.npz') as z:d.v23=z['proposed']
        with np.load(C/f'symptoms_{tag}.npz') as z:d.prior=z['blend'];d.half=z['half_prior']
        d.auto=d.pid[d.idx]>=AUTO
        with open(f,'wb') as h:pickle.dump(d,h,protocol=5)
    assert (len(d.pid),d.auto.sum())==(218,30)
    assert all(not np.intersect1d(f.tr,f.te).size for f in d.folds)
    for f in d.folds:
        f.last=d.prior[f.rep,f.row]
        f.ref=d.p[f.rep,f.row]
    return d
def sha(p):return sha256(p.read_bytes()).hexdigest()
def scorecenters(u,x):
    return fastproj(np.broadcast_to(x,(len(u),len(x))),u)
def groups24(d):
    yield 'all',np.ones(d.n,bool)
    if d.auto.any() and (~d.auto).any():
        yield 'auto',d.auto;yield 'manual',~d.auto
def ci(x):return tuple(np.quantile(x,[.025,.975]))
def guard(u,p):
    assert (np.isfinite(p)).all() and p.min()>=-1e-7 and p.max()<=24+1.e-7
    for t in range(10,15):assert np.all(abs(t-u)+1e-7>=abs(t-p))
def metrics24(d,models,full=False):
    rows=[];ym=d.Y[:,FOCUS]
    for arm,p in models.items():
        assert p.shape==d.template.shape and p.min()>=-1.e-8 and p.max()<=3+1.e-8
        np.testing.assert_allclose(p.sum(2),d.template.sum(2),atol=1.e-8,rtol=0)
        for mode,sub in groups24(d):
            a=ym[sub]-d.template[:,sub];b=ym[sub]-p[:,sub];prev=ym[sub]-d.prior[:,sub]
            v=(a*a-b*b);l=abs(a)-abs(b);z=v.mean((0,1));m=l.mean((0,1));w=v.mean(1)
            rows.append(dict(stage=d.stage,mode=mode,n=sub.sum(),repeats=d.reps,arm=arm,
               F=z[1],F_mae=m[1],I=z[0],A=z[2],three=z.mean(),mae=m.mean(),vs23_F=(prev*prev-b*b)[:,:,1].mean(),
               F_wins=(w[:,1]>1.e-9).sum(),F_mae_wins=(l.mean(1)[:,1]>1.e-9).sum(),all_wins=(w.min(1)>1.e-9).sum(),
               mse=(b*b)[:,:,1].mean(),F_ccc=ccc(ym[sub,1],p[:,sub,1]).mean(),CCC3=macro_ccc(ym[sub],p[:,sub]),size=abs(a-b).mean()))
    return pd.DataFrame(rows)
def corr(a,b):
    x=a.ravel();y=b.ravel()
    return np.corrcoef(x,y)[0,1] if min(x.std(),y.std())>1.e-9 else 0.
def diagnostics(d):
    tb=[];t=d.Y.sum(1);a=d.template[:,:,1];error=d.Y[:,3]-a
    def info(f):
        m=scorecenters(f.u,f.y.mean(0))
        return dict(primary_sleep=f.q[:,2]-m[:,2],profile_sleep=f.ref[:,2]-m[:,2],
                    primary_motor=f.q[:,7]-m[:,7],primary_energy=f.q[:,3]-m[:,3],predicted_sum=f.u)
    views=stack_output(d,info)
    R=contrast_matrix(d.Y,'matched')
    views.update(update23=d.prior[:,:,1]-a,personal22=d.old[:,:,3]-a,speech_only=d.prior[:,:,1]-d.half[:,:,1])
    for mode,sel in groups24(d):
        r=contrast_matrix(d.Y[sel],'matched');y=d.Y[sel];fat=y[:,3]
        for name,v in views.items():
            dx=v[:,sel];e=error[:,sel]
            tb.append(dict(stage=d.stage,mode=mode,feature=name,n=sum(sel),repeats=d.reps,
               mean=dx.mean(),target_mean=e.mean(),corr_target=corr(dx,e),corr_fatigue=corr(dx.mean(0),fat),
               matched_fatigue=corr(r@dx.mean(0),r@fat),matched_sleep=corr(r@dx.mean(0),r@y[:,2]),
               matched_sleep_fatigue=corr(r@y[:,2],r@fat),matched_difference=corr(r@dx.mean(0),r@(fat-y[:,0])),
               mean_term=2*e.mean()*dx.mean(),covariance_term=2*np.mean((e-e.mean())*(dx-dx.mean())),step_cost=np.mean(dx*dx)))
    return pd.DataFrame(tb)
if __name__=='__main__':
    with threadpool_limits(1):
        a=pd.concat([diagnostics(data(t)) for t in ('original','interview')])
        save(a,'表386_疲劳修正的个体相关与同分睡眠信号')
        print(a.query("stage=='interview' or mode=='manual'").iloc[:,[0,1,2,7,9,10,11,12]].round(4).to_string(index=False))
