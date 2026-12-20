"""Precommit one system and named controls. No official questionnaire provided to prediction."""
from fixedscore25 import outer_weights,stable_policy,raw,views
from core25 import *
from concord25 import assign
from freeze24 import verify as previous_check
from hashlib import sha256
import json
OWN=['base25','vital25','episodes25','spread25','belief25','checks25','minimax25','route25','budget25','fixedscore25','fatigue25','separate25','core25','concord25','freeze25']
RULE='scaled_fixedF'
def checksum(p):return sha256(p.read_bytes()).hexdigest()
def finalsum(f,old,new,total,auto):
    p=old.copy();p[:,FOCUS]=new
    calibrated=assign(f,p,total,RULE)
    z=fastproj(p,total)
    np.testing.assert_allclose(z[:,3],calibrated[:,3],atol=1.e-8)
    full=np.where(auto[:,None],calibrated,z)
    return dict(combined=full,no_scale=z,score_only=fastproj(old,total),
                item_only=assign(f,p,f.u,RULE) if auto.all() else np.where(auto[:,None],assign(f,p,f.u,RULE),p))
def obtain():
    previous_check();verify();d=dev('original');w,t,ok=outer_weights()
    assert np.isfinite(w).all() and abs(w.sum()-1)<1.e-8
    previous=np.load(R/'prediction.npz')
    with np.load(C/'official23_prediction.npz') as z:old=z['new_fixed_profile']
    with np.load(OUT/'locked_official.npz') as f:
        m=f['template'][0][:,FOCUS];prior=f['assigned'][0][:,FOCUS]
    tr=np.arange(218);te=np.arange(218,274)
    with np.load(W/'edaic_midband_newfolds/cv_-1_0.npz') as a:
        np.testing.assert_array_equal(a['train_pid'],d.pid)
        pid=groups('source')
        np.testing.assert_array_equal(a['held_pid'],pid[~np.isin(pid,d.pid)])
        auto=(a['held_pid']>=600)
        assert auto.all()
        cv=inner('official',-1,0,tr,a['u0'])
        f=NS(tr=tr,te=te,y=d.Y,pred=cv.sum(1),cv=cv,u=a['u'],q=a['q'],p24=previous['ab_model'],
             v24=previous['total'],m=m,prior=prior,ref=old,last=old[:,FOCUS])
    v=views('full');e=episodes('full')
    for j,x in episodes('dev').items():np.testing.assert_allclose(e[j][:218],x,atol=1.e-10,rtol=0)
    for j,x in views('dev').items():np.testing.assert_allclose(v[j][:218],x,atol=1.e-10,rtol=0)
    p=raw(v,f,e)
    u=stable_policy(w,f,auto,p)
    guard(f.u,u)
    b=allocation(f,pool_features('full'),e,f.p24,auto)
    endpoints=finalsum(f,previous['profile'],b['model'],u,auto)
    for k,x in endpoints.items():
        np.testing.assert_allclose(x.sum(1),u if k!='item_only' else f.u,atol=1.e-7,rtol=0)
        assert np.isfinite(x).all() and x.min()>=-1.e-8 and x.max()<=3+1.e-8
    return dict(total=u,**endpoints,**{'ab_'+k:v for k,v in b.items()}),dict(weights=w.tolist(),solved=bool(ok),margin=t)
def check():
    previous_check();h=json.loads((S/'commit.json').read_text(encoding='utf8'))
    for k in OWN:assert h[k]==checksum(W/f'{k}.py')
    assert h['plan']==checksum(W/'plan25.md')
    assert h['prediction']==checksum(S/'one.npz')
    assert h['policy']=='spread_2' and h['profile']==FKEY and h['ccc']==RULE
    return h
def run():
    out,info=obtain()
    path=S/'one.npz'
    if path.exists():
        h=check()
        with np.load(path) as x:
            for k,z in out.items():np.testing.assert_allclose(z,x[k],rtol=0,atol=1e-8)
    else:
        h={k:checksum(W/f'{k}.py') for k in OWN}
        np.savez_compressed(path,**out)
        h.update(plan=checksum(W/'plan25.md'),n=56,policy='spread_2',profile=FKEY,ccc=RULE,prediction=checksum(path),**info)
        (S/'commit.json').write_text(json.dumps(h,indent=2),encoding='utf8')
        check()
    print('Saved one candidate, controls and checksums.',h['prediction'],h['solved'])
if __name__=='__main__':
    with threadpool_limits(1):run()
