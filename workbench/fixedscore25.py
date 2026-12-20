"""Re-fit the complete combination with training rows only. No selection using official labels."""
from budget25 import *
POLICY='spread_2'
def stable_policy(w,f,automatic,g):
    d=g['stages'];s=f.u
    return bounded(s,s+np.where(automatic,d@w,d[:,0]),automatic,2.)
def outer_weights():
    d=dev('original');b=build_bank(d)
    with np.load(W/'edaic_midband_newfolds/cv_-1_0.npz') as h:cv=inner('official',-1,0,np.arange(218),h['u0'])
    np.testing.assert_allclose(d.orig[1],cv,atol=1.e-8,rtol=0)
    return weighting(regime(d,{k:a[1:2] for k,a in b.items()}),'spread')
def inner25(d,f,v,e):
    n=len(f.tr);reg={}
    folder=S/d.stage
    for j,(a,h) in enumerate(KFold(5,shuffle=True,random_state=42).split(f.tr)):
        tr,te=f.tr[a],f.tr[h]
        path=folder/f'deep_{f.num}_{j}.npz'
        with np.load(path) as z:
            np.testing.assert_array_equal(z['learn'],tr);np.testing.assert_array_equal(z['val'],te)
            cv=z['items']
        assert not np.intersect1d(f.te,np.r_[tr,te]).size
        g=NS(tr=tr,te=te,pred=cv.sum(1),cv=cv,u=f.cv[h].sum(1),q=f.cv[h],y=d.y[tr])
        put(reg,raw(v,g,e),h,n)
    return reg
def evaluate(d):
    g=build_bank(d);v=views('dev');e=episodes('dev')
    out={};logs=[]
    for f in d.folds:
        path=S/(f'inner_{f.num}.npz' if d.stage=='original' else f'nest_{d.stage}_{f.num}.npz')
        if path.exists():
            with np.load(path) as z:innerb=dict(z)
        else:
            innerb=inner25(d,f,v,e)
            np.savez_compressed(path,**innerb)
        np.testing.assert_allclose(f.pred,innerb['primary'],atol=1.e-8,rtol=0)
        sub=NS(stage='in',Y=f.y,n=len(f.tr),reps=1,auto=d.pid[f.tr]>=600)
        ds=regime(sub,{k:t[None] for k,t in innerb.items()})
        w,t,ok=weighting(ds,'spread')
        free=weighting(ds,'free')[0]
        logs.append(dict(stage=d.stage,fold=f.num,solved=ok,margin=t,**dict(zip(NAMES,w))))
        b={k:a[f.rep,f.row] for k,a in g.items()}
        auto=d.pid[f.te]>=600
        z=stable_policy(w,f,auto,b)
        reg=dict(primary=f.u,previous=f.v24,model=z,uniform=stable_policy(np.ones(len(w))/len(w),f,auto,b),
              no_limit=stable_policy(free,f,auto,b),joint=stable_policy(w,f,np.ones_like(auto),b),
              cap=stable_policy(w,f,np.zeros_like(auto),b))
        for name,x in reg.items():out.setdefault(name,np.full_like(d.total,np.nan))[f.rep,f.row]=x
        if f.num%10==9:print('nested',d.stage,f.num+1,flush=True)
    if d.stage=='original':
        with np.load(S/'nested_scores.npz') as z:
            p=bounded(d.total,z['spread_capped_manual'],d.auto,2.)
            np.testing.assert_allclose(out['model'],p,rtol=0,atol=1.e-7)
    np.savez_compressed(S/f'total_{d.stage}.npz',**out)
    return screen(d,out),logs
def run(tags):
    frames=[];logs=[]
    for tag in tags:
        q,a=evaluate(dev(tag));frames.append(q);logs+=a
        print(q.query("arm=='model'").iloc[:,[0,1,8,9,10,11,12,14,15,17,18,19]].round(6).to_string(index=False),flush=True)
    if len(tags)==3:
        save(pd.concat(frames),'表435_锁定删人组合的开发追加和内部自动访谈留出')
        save(logs,'表436_总分权重与求解状态全部训练折')
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1:] or DEV)
