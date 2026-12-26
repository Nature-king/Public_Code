from fold import *
import edaic_midband_retrain as r
from confirm24 import evaluate
from sklearn.model_selection import KFold
def run():
    fn=D/'fresh_base.npz'
    if not fn.exists():
        r.init()
        a,b=r.dev,r.test
        z=np.load(D/'uniform.npz')
        np.testing.assert_array_equal(z['pids'],r.c.pids)
        r.x.official_train=np.array([],int)
        r.x.audio=z['w2v']
        q=r.produce(a,b)[2]
        cv=np.empty((218,8))
        for i,(learn,hold) in enumerate(KFold(5,shuffle=True,random_state=42).split(a)):
            cv[hold]=r.produce(a[learn],a[hold])[2]
            print('inner',i,flush=True)
        np.savez(fn,q=q,cv=cv,pid=r.c.pids[np.r_[a,b]])
    u=np.load(fn)
    d=data('original')
    arch=np.load(W/'edaic_midband_newfolds/cv_-1_0.npz')
    pid=np.r_[d.pid,arch['held_pid']]
    np.testing.assert_array_equal(u['pid'],pid)
    e=prepare(pid)
    vec=soft.inputs('source',pid)[0]
    a=np.arange(218);b=np.arange(218,274)
    v=pool_features('full');x=blocks24(v);h=views('full')
    for name,q,cv in [('check',arch['q'],inner('official',-1,0,a,arch['u0'])),('uniform',u['q'],u['cv'])]:
        f=NS(tr=a,te=b,pred=cv.sum(1),cv=cv,y=d.Y,u=q.sum(1),q=q)
        pp,m=template22(f,e)
        full=pp.copy()
        loc=soft.local_predictions(m,f.y,a,b,{'capacity':vec['capacity']})['capacity']
        cap=pp.copy();cap[:,J]=.5*(loc+pp[:,J])
        full[:,J]=m
        g=old.complete(full,cap,f.prior)
        f.ref=g;f.last=f.prior
        delta=deltas(f,v,x)
        out=g.copy()
        out[:,FOCUS]=.5*(profile(f,delta,'mixed-both-half-prior')+profile(f,delta,'sleep-both-half-prior'))
        total=evaluate(h,f)['model']
        model=fastproj(out,total)
        if name=='check':
            z=np.load(R/'prediction.npz')
            for key,val in [('total',total),('profile',out),('model',model)]:
                print(key,abs(z[key]-val).max())
                np.testing.assert_allclose(z[key],val,atol=1e-7,rtol=0)
        else:np.savez(D/'uniform_pred.npz',pid=pid[b],base=q,refined=model)
if __name__=='__main__':
    with threadpool_limits(1):run()
