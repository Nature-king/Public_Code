"""Apply folds to both their original dev holdouts (for an exact replay check) and the unseen response vectors."""
from freeze26 import *
import freeze25 as f25,freeze24 as f24, fixedscore25 as sc, fixed23 as f23,focus22_fixed as f22, seven21_model as f21,seven21_soft as soft
from types import SimpleNamespace
import time,sys
from brief23 import r
X=W/'review27_local'
@lru_cache(None)
def prepare():
    verify()
    d,z=raw('extra');ids=groups('source')
    pid=np.r_[d.pid,ids[~np.isin(ids,d.pid)]]
    with np.load(W/'ext_cache/edaic_m3.npz') as f:
        np.testing.assert_array_equal(pid[218:],f['pids'][f['split']=='test'])
        np.testing.assert_array_equal(pid[:218],f['pids'][f['split']!='test'])
    a=f21.features('source',pid)
    soft0=soft.inputs('source',pid)[0]
    inp=f22.inputs(pid,vectors=False)['single']
    meas=f22.measurements(pid)
    v=pool_features('full')
    bl=f24.blocks24(v)
    vv=views('full');ep=episodes('full')
    for k,s in signals2('dev').items():np.testing.assert_allclose(s,signals2('full')[k][:218],atol=1e-9,rtol=0)
    return NS(**locals())
def first(d,p,train,test,q,cv,y):
    pre,sleep=f21.predict(y,cv,q,train,test,p.a)
    def full(items):
        x=q.copy();x[:,2]=sleep;x[:,f21.J]=items
        return x
    base=full(pre['template'])
    cap=soft.local_predictions(pre['template'],y,train,test,{'capacity':p.soft0['capacity']})['capacity']
    old=full(.5*(pre['personal']+cap))
    m=base[:,SUB]
    b=f22.head(p.meas,train,test,m,y)
    mod=f22.RelativeProfile.fit(y[:,SUB],p.inp[train])
    b['direction_single']=pr(m+mod.adjustment(p.inp[test]),m.sum(1))
    assigned=f22.complete(base,old,f22.choose(m,b))
    raw0=f23.predict(p.v,p.v,train,test,y,main_only=True)
    prev=assigned.copy();prev[:,SUB]=f23.bank(m,assigned[:,SUB],raw0)['blend']
    return m,assigned,prev
def apply(i):
    p=prepare();d=p.d;fold=d.folds[i];train=fold.tr
    with np.load(X/f'base{i}.npz') as cache:
        n=int(cache['n']);q=cache['q'];u=cache['u'];s=cache['s']
        assert cache['errors'].max()<1e-6
        np.testing.assert_array_equal(cache['tr'],np.load(W/f'edaic_midband_newfolds/cv_{[31415,27182,16180,*range(11001,11008)][i//5]}_{i%5}.npz')['tr'])
        np.testing.assert_array_equal(fold.q,q[:n]);np.testing.assert_allclose(fold.u,u[:n],atol=1.e-8,rtol=0)
    test=np.r_[fold.te,np.arange(218,274)]
    assert not np.intersect1d(train,test).size
    cv=fold.cv;y=fold.y
    m,assigned,prev=first(d,p,train,test,q,cv,y)
    err={}
    def eq(k,x,ref):
        err[k]=np.max(abs(x[:n]-ref))
        np.testing.assert_allclose(x[:n],ref,rtol=0,atol=1.e-7,err_msg=k)
    eq('template',m,fold.m)
    eq('prior',assigned[:,SUB],fold.prior)
    eq('early',prev,fold.ref)
    auto=p.pid[test]>=600
    f=NS(tr=train,te=test,auto=auto,train_auto=d.pid[train]>=600,y=y,pred=cv.sum(1),cv=cv,q=q,u=u,
            prior=assigned[:,SUB],ref=prev,m=m,last=prev[:,SUB],s=s,rep=fold.rep,num=i)
    f.v24=f24.propose(p.vv,f,f24.KEY)[f24.KEY];eq('score24',f.v24,fold.v24)
    f.a24=f24.frozen_profile(f,p.v,p.bl);f.p24=f.a24['model'];eq('profile24',f.p24,fold.p24)
    mid=prev.copy();mid[:,SUB]=f.p24
    with np.load(S/f'nest_extra_{i}.npz') as file:
        sub=NS(stage='in',Y=f.y,n=len(train),reps=1,auto=f.train_auto)
        wt=sc.weighting(sc.regime(sub,{k:v[None] for k,v in file.items()}),'spread')[0]
    row0=r(436).query('stage=="extra" and fold==@i')
    np.testing.assert_allclose(wt,row0[sc.NAMES].values[0],rtol=0,atol=1.e-7)
    f.wide=f25.stable_policy(wt,f,auto,f25.raw(p.vv,f,p.ep))
    eq('wide',f.wide,fold.wide)
    f.a25=f25.allocation(f,p.v,p.ep,f.p24,auto);eq('profile25',f.a25['model'],fold.a25['model'])
    f.z25=protected(prior_proposals(d,f,p.vv,f.wide)['robust'],u,f.v24)
    eq('robust',f.z25,fold.z25)
    h=heads(f,'full')
    f.u26=policy(f,fuse(f,h))['auto_y']
    eq('score26',f.u26,fold.u26)
    e=fit(f,load('full'));f.b=profile(f,e)
    out=allocation(f,evidence(f,'full'))
    out.update(previous=fastproj(mid,f.v24),primary=q,r25=f25.finalsum(f,mid,f.a25['model'],f.wide,auto)['combined'],
             later=f25.finalsum(f,mid,f.a25['model'],f.z25,auto)['combined'])
    for k,x in out.items():eq(k,x,p.z[k][fold.rep,fold.row])
    for k,x in f.b.items():eq('ab_'+k,x,fold.b[k])
    pack={**out,**{'ab_'+k:x for k,x in f.b.items()},'s':s,'ref':prev,'v24':f.v24,'m':m,'prior':f.prior,
          'p24':f.p24,'z25':f.z25,'wide':f.wide,'u26':f.u26,**{'head_'+k:x for k,x in h.items()}}
    for key in pack:assert len(pack[key])==n+56,key
    return {k:v[n:] for k,v in pack.items()},err
def run():
    import json
    with threadpool_limits(1):
        for i in range(1 if '--one' in sys.argv else 50):
            path=X/f'apply{i}.npz'
            if path.exists():continue
            start=time.monotonic()
            out,err=apply(i)
            np.savez_compressed(path,**out)
            (X/f'compare{i}.json').write_text(json.dumps(err),encoding='utf8')
            print(i,max(err.values()),time.monotonic()-start,flush=True)
if __name__=='__main__':run()
