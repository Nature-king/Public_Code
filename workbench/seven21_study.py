"""Nested selector uses train-only deep crossfits. Outputs contain no row identifiers."""
from seven21_model import J, NEW, CACHE, POOL, features, predict, pr
from person20_eval import (W,O,np,pd,threadpool_limits,save,get_inputs,group_rows,
        load_folds,inner,macro_ccc,ccc_across_rows,exact_pairs,match_projected)
from sklearn.model_selection import KFold
import sys

def nested(y,tr,cv,i,d):
    cost={k:0. for k in POOL}
    for j,(a,h) in enumerate(KFold(5,shuffle=True,random_state=42).split(tr)):
        with np.load(CACHE/f'deep_{i}_{j}.npz') as f:
            np.testing.assert_array_equal(f['learn'],tr[a])
            np.testing.assert_array_equal(f['val'],tr[h])
            z,_=predict(y[tr[a]],f['items'],cv[h],tr[a],tr[h],d)
        for key in POOL:
            cost[key]+=np.square(z[key]-y[tr[h]][:,J]).sum()/(len(tr)*7)
    return min(cost,key=cost.get),cost

def run(stage,deep=False):
    pid,y,sig,_=get_inputs(stage)
    idx=group_rows(stage,pid)
    d=features('source',pid)
    np.testing.assert_allclose(d.raw,sig,atol=1e-6)
    out={};choices=[];pairdata=[]
    for i,(seed,tr,te,ins,s,u,q,b,w) in enumerate(load_folds(stage,pid)):
        cv=inner(stage,seed,i,tr,ins)
        np.testing.assert_allclose(q.sum(1),u,rtol=0,atol=1e-8)
        if deep:
            assert stage=='original'
            win,cost=nested(y,tr,cv,i,d)
            choices.append(dict(repeat=seed,fold=i%5+1,n=len(te),chosen=win,**cost))
        z,sleep=predict(y[tr],cv,q,tr,te,d)
        if deep:z['nested']=z[win]
        # Matches are constructed after training and prediction within each outer fold.
        ix=exact_pairs(y[te].sum(1),s,pid[te]>=600,3.)
        pairdata.extend([(seed,*a) for a in te[ix]])
        for key,v in z.items():
            a=out.setdefault(key,{}).setdefault(seed,np.full_like(y,np.nan))
            assert np.isnan(a[te]).all()
            a[te,2]=sleep
            a[np.ix_(te,J)]=v
            np.testing.assert_allclose(a[te].sum(1),u,rtol=0,atol=1e-8)
        if i%5==4:print(stage,i+1,flush=True)
    z={k:np.stack(list(v.values()))[:,idx] for k,v in out.items()}
    assert all(np.isfinite(v).all() for v in z.values())
    prior=pd.read_csv(next(O.glob('表234_*'))).query('group==@stage and arm=="personal"').iloc[0]
    np.testing.assert_allclose(np.mean((z['personal']-y[idx])**2),prior.mse,rtol=0,atol=1e-8)
    lookup={k:j for j,k in enumerate(idx)}
    seeds=list(out['personal'])
    pairs=np.asarray([(seeds.index(a),lookup[b],lookup[c]) for a,b,c in pairdata],int).reshape(-1,3)
    np.savez_compressed(NEW/('res_'+stage+'.npz'),labels=y[idx],pairs=pairs,overlap=d.overlap[idx],**z)
    if choices:save(choices,'表257_非睡眠七项_训练内层五折选择')
    return y[idx],z,pairs

def metrics(stage,y,z):
    ans=[]
    for key,v in z.items():
        p=v[:,:,J];t=y[:,J]
        e=p-t
        sub=abs(p.sum(2)-t.sum(1))
        total=v.sum(2);actual=y.sum(1)
        err=np.square(e)
        other=np.square(z['template'][:,:,J]-t)
        ans.append(dict(stage=stage,arm=key,n=len(y),repeats=len(v),mse=err.mean(),mae=abs(e).mean(),
          ccc=macro_ccc(t,p),mse_gain=(other-err).mean(),wins=int(((other-err).mean((0,1))>1e-10).sum()),
          mse8=np.mean((v-y)**2),mae8=np.mean(abs(v-y)),ccc8=macro_ccc(y,v),
          total_mae=abs(total-actual).mean(),total_ccc=ccc_across_rows(actual,total).mean(),
          max_diff_total=abs(total-z['personal'].sum(2)).max(),
          max_diff_sleep=abs(v[:,:,2]-z['personal'][:,:,2]).max()))
    return pd.DataFrame(ans)
if __name__=='__main__':
    with threadpool_limits(limits=2):
        for tag in sys.argv[1:]:
            which='original' if tag=='deep' else tag
            y,z,_=run(which,tag=='deep')
            tab=metrics(which,y,z)
            print(tab.sort_values('mse').iloc[:,[1,4,5,6,7,8]].head(30 if which=='original' else 5).round(6).to_string(index=False))
            if tag=='deep':save(tab,'表256_非睡眠七项_固定总分和睡眠的开发集对照')

