from profile24 import *
import focus22_fixed as old
from person20_eval import kernel_inputs,pools
from nested23 import inner_data
from seven21_model import J
import seven21_soft as soft
from pathlib import Path
D=Path(__file__).resolve().parent
def prepare(pid):
    return NS(x=kernel_inputs('source',pid)['weighted'],v=pools('source',pid)['confident'],a=old.measurements(pid),raw=old.inputs(pid,vectors=False)['single'])
def template22(g,e):
    tr,te=g.tr,g.te
    mod=old.PersonalProfile.fit(g.y,g.cv,e.x[tr],e.v[tr])
    pp=mod.predict(g.q,e.x[te],e.v[te])
    m=pr(np.broadcast_to(g.y[:,J].mean(0),(len(te),7)),pp.sum(1)-pp[:,2])
    g.m=m[:,TARGET]
    z=old.head(e.a,tr,te,g.m,g.y)
    dr=old.RelativeProfile.fit(g.y[:,FOCUS],e.raw[tr])
    z['direction_single']=pr(g.m+dr.adjustment(e.raw[te]),g.m.sum(1))
    g.prior=old.choose(g.m,z)
    return pp,m
def nested():
    d=data('original');e=prepare(d.pid);v=pool_features('dev');x=blocks24(v)
    keys=[f'{g}-{i}-{j}-{r}' for g in ['mixed','acoustic','direction','text','sleep'] for i in ['both','none'] for j in ['half','full'] for r in ['prior','half','isolate']]
    import scipy.stats as st
    bank=np.load(R/'fusion_original.npz');assert set(bank.files)==set(keys)
    # Sensitivity policy: equal ranks for autonomous fatigue MSE and MAE.
    # Break ties by pooled three-item MSE, then key. Compare top one and two-variant averaging.
    a=d.p.copy();b=a.copy();rows=[]
    for f in d.folds:
        m0=f.m.copy();p0=f.prior.copy()
        template22(f,e)
        np.testing.assert_allclose(m0,f.m,atol=2e-6)
        np.testing.assert_allclose(p0,f.prior,atol=2e-6)
        loc=D/f'inner_{f.num}.npy'
        if loc.exists(): inner_bank=np.load(loc)
        else:
            inner_bank=np.full((60,len(f.tr),3),np.nan)
            for h,g in inner_data(d,f):
                template22(g,e)
                delta=deltas(g,v,x)
                inner_bank[:,h]=np.stack([profile(g,delta,k) for k in keys])
            assert np.isfinite(inner_bank).all()
            np.save(loc,inner_bank)
        err=inner_bank-f.y[:,FOCUS]
        fa=err[:,d.auto[f.tr],1]
        rank=st.rankdata((fa**2).mean(1))+st.rankdata(abs(fa).mean(1))
        order=np.lexsort((keys,(err**2).mean((1,2)),rank))
        k,l=keys[order[0]],keys[order[1]]
        rows.append([f.rep,f.num,fa.shape[1],k,l])
        a[f.rep][np.ix_(f.row,FOCUS)]=bank[k][f.rep,f.row]
        b[f.rep][np.ix_(f.row,FOCUS)]=.5*(bank[k][f.rep,f.row]+bank[l][f.rep,f.row])
        print(f.num,k,l,flush=True)
    pd.DataFrame(rows,columns=['repeat','fold','n_auto','first','second']).to_csv(D/'inner_choices.csv',index=False)
    u=np.load(R/'nested.npz')['nested']
    for j in (a,b):np.testing.assert_allclose(j.sum(2),d.total,atol=1e-7)
    np.savez(D/'reselect.npz',one=a,two=b,both=fastproj(b,u))
if __name__=='__main__':
    with threadpool_limits(1):nested()
