from uniform import *
def build():
    d=data('original');r.init()
    z=np.load(D/'uniform.npz');np.testing.assert_array_equal(z['pids'],r.c.pids)
    np.testing.assert_array_equal(r.c.pids[r.dev],d.pid)
    r.x.official_train=np.array([],int);r.x.audio=z['w2v']
    for f in d.folds:
        fn=D/f'fresh_{f.num}.npz'
        if fn.exists():continue
        tr,te=r.dev[f.tr],r.dev[f.te];cv=np.empty_like(f.cv)
        for a,b in KFold(5,shuffle=True,random_state=42).split(tr):cv[b]=r.produce(tr[a],tr[b])[2]
        q=r.produce(tr,te)[2]
        np.savez(fn,cv=cv,q=q)
        print('generated',f.num,flush=True)
    pid=d.pid;e=prepare(pid);vec=soft.inputs('source',pid)[0];v=pool_features('dev');x=blocks24(v);h=views('dev')
    def one(org,repeat):
        f=NS(**vars(org));a,b=f.tr,f.te
        if repeat:
            fresh=np.load(D/f'fresh_{f.num}.npz')
            f.q=fresh['q'];f.u=f.q.sum(1);f.cv=fresh['cv'];f.pred=f.cv.sum(1)
        pp,m=template22(f,e)
        cap=pp.copy();loc=soft.local_predictions(m,f.y,a,b,{'capacity':vec['capacity']})['capacity']
        cap[:,J]=.5*(loc+pp[:,J])
        pp[:,J]=m
        g=old.complete(pp,cap,f.prior)
        delta=deltas(f,v,x);g[:,FOCUS]=.5*(profile(f,delta,'mixed-both-half-prior')+profile(f,delta,'sleep-both-half-prior'))
        return {'base':f.q,'refined':fastproj(g,evaluate(h,f)['model'])}
    bank=stack_output(d,lambda f:one(f,False))
    expected=d.p.copy();expected[:,:,FOCUS]=np.load(R/'profile_original.npz')['model']
    np.testing.assert_allclose(bank['refined'],fastproj(expected,np.load(R/'total_original.npz')['model']),atol=2e-6)
    np.savez(D/'fresh_dev.npz',**stack_output(d,lambda f:one(f,True)))
if __name__=='__main__':
    with threadpool_limits(1):build()
