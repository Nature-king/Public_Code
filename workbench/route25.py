"""Cross-fit the decision combination inside development folds. No official outcomes."""
from minimax25 import *
from nested23 import inner_data,bank as put
import json
def decisions(v):
    a=v['stages'];old=v['last'];u=v['primary']
    return {'primary':u,'previous':old,'constant_cap':u+a[...,0],
            'uniform':u+a.mean(-1),'smooth':u+a[...,7:].mean(-1)}
def weighting(ds,method):
    # Fit either the entire training group or separate known protocols.
    cap=.35 if method in ['spread','average'] else 1.
    w,t,ok=fit(ds,.01,cap,method!='average')
    if not ok or not np.isfinite(t):
        return np.full(len(NAMES),1./len(NAMES)),0.,False
    return w,t,ok
def train_policy(d,table,outer_auto,evalbank,store,fold):
    ds=regime(d,table)
    out=decisions(evalbank);x=evalbank['stages'];u=evalbank['primary']
    for method in ('spread','free','average'):
        def solve_part(part,label):
            w,t,ok=weighting(part,method)
            store.append(dict(fold=fold,rule=method,part=label,n=len(part[0][1]),margin=t,solved=ok,**dict(zip(NAMES,w))))
            return u+x@w
        pooled=solve_part(ds,'pooled')
        adapt=pooled.copy()
        for g,m in [('auto',outer_auto),('manual',~outer_auto)]:
            sub=[k for k in ds if k[0].endswith(g)]
            if sub and len(sub[0][1])>=15 and m.any():adapt[...,m]=solve_part(sub,g)[...,m]
        out[method]=pooled;out[method+'_protocol']=adapt
        out[method+'_partial']=.5*(pooled+adapt)
    # A transparent fallback, with no condition on any target response.
    for k in ('spread','spread_protocol','uniform','smooth'):
        out[k+'_capped_manual']=np.where(outer_auto,out[k],out['constant_cap'])
    return out
def nested():
    v=views('dev');e=episodes('dev')
    d=dev('original');main=build_bank(d)
    out={};rows=[]
    for f in d.folds:
        reg={};path=S/(f'inner_{f.num}.npz')
        if path.exists():
            with np.load(path) as z:reg=dict(z)
        else:
            for h,g in inner_data(d,f):
                assert np.intersect1d(g.tr,f.te).size==0 and not np.intersect1d(g.te,f.te).size
                put(reg,raw(v,g,e),h,len(f.tr))
            np.savez_compressed(path,**reg)
        dd=NS(stage='in',Y=f.y,n=len(f.tr),reps=1,auto=d.pid[f.tr]>=600)
        results=train_policy(dd,{k:h[None] for k,h in reg.items()},d.pid[f.te]>=600,
                       {k:h[f.rep,f.row] for k,h in main.items()},rows,f.num)
        for k,y in results.items():
            out.setdefault(k,np.full_like(d.total,np.nan))[f.rep,f.row]=y
        if f.num%5==4:print('fold',f.num+1,flush=True)
    assert all(np.isfinite(y).all() for y in out.values())
    save(rows,'表432_嵌套开发每一折的总分组合权重和可行状态')
    np.savez_compressed(S/'nested_scores.npz',**out)
    tab=screen(d,out)
    save(tab,'表433_仅用训练人群拟合删人约束和按访谈方式校准的折外复核')
    print(tab.query("mode=='all'").sort_values('loo_ccc',ascending=False).iloc[:5,[2,8,9,10,11,12,17]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):nested()
