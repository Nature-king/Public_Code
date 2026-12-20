"""Development-only exploration of the maximal pointwise-protected interval.
The CCC gain proxy holds training moments fixed. Only the absolute-error bound is exact.
"""
from scoreaudit23 import *
def reflected(u):return np.clip(2*np.clip(u,10,14)-u,0,24)
def prove(u,v):
    q=reflected(u)
    assert np.all(v>=np.minimum(u,q)-1.e-8) and np.all(v<=np.maximum(u,q)+1.e-8)
    for t in range(10,15):assert (abs(v-t)<=abs(u-t)+1.e-8).all()
def distrib(K,f):
    y=f.y.sum(1)
    H=(y[:,None]>=np.arange(1,25)).astype(float)
    P=H.mean(0)+fit_kernel(K,H-H.mean(0),4.)
    return np.sort(np.clip(P,0,1),axis=1)[:,::-1]
def absolute_loss(p):
    mean=p.sum(1);cs=np.c_[np.zeros(len(p)),np.cumsum(p,1)]
    index=np.arange(len(p));q=np.c_[p,np.zeros(len(p))]
    def loss(x):
        x=np.clip(x,0,24);h=x.astype(int)
        return mean+x-2*(cs[index,h]+(x-h)*q[index,h])
    return loss
def risk_gain(p,u,mu,sd,c,radius):
    sig=np.sign(np.clip(u,10.,14.)-u)
    m=p.sum(1);loss=absolute_loss(p)
    base=loss(u)
    def gain(t):
        delta=sig*t
        ma=base-loss(u+delta)
        cc=(delta*(m-mu)-c*delta*(u-mu+delta*.5))/sd
        return np.minimum(ma,cc)
    # Both functions are concave on the feasible interval. The lower envelope is concave too.
    left=np.zeros(len(u));right=radius.copy()
    for _ in range(48):
        a=(2*left+right)/3;b=(2*right+left)/3
        up=gain(a)<gain(b)
        left=np.where(up,a,left);right=np.where(up,right,b)
    step=.5*(left+right)
    step=np.where(gain(step)>1.e-8,step,0.)
    step=np.where((gain(radius)>=gain(step)-1.e-10)&(gain(radius)>1.e-8),radius,step)
    return u+sig*step
def compute(v,f):
    u=f.u;y=f.y.sum(1);mu=y.mean();c=float(ccc(y,f.pred));sd=y.std()
    B,P,G=features_for(v,f,['semantics','sound'])
    aux=regression(G['semantics'],f,.7)
    p=distrib(P+G['sound'],f);med=(p>.5).sum(1);best=mu+(p.sum(1)-mu)/c
    sig=np.sign(np.clip(u,10,14)-u)
    near=abs(np.clip(u,10,14)-u);far=abs(reflected(u)-u)
    strict=np.maximum(0.,sig*(aux-u)-2.)
    limit=np.maximum(0.,np.minimum(sig*(med-u),sig*(best-u)))
    current=u+sig*np.minimum.reduce([near,np.ones(len(u)),limit,np.maximum(0.,np.minimum(near,sig*(aux-u))-2.)])
    out=dict(primary=u,fixed=current,relax_confirmation=u+sig*np.minimum.reduce([near,np.ones(len(u)),limit,strict]),
        reflect_only=u+sig*np.minimum.reduce([far,np.ones(len(u)),limit,np.maximum(0.,np.minimum(far,sig*(aux-u))-2.)]),
        reflect_median=u+sig*np.minimum.reduce([far,limit,strict]))
    for name,radius in [('risk_near',np.minimum(near,strict)),('risk_reflected',np.minimum(far,strict)),
         ('risk_one',np.minimum.reduce([far,strict,np.ones(len(u))])),('no_confirm',far)]:
        out[name]=risk_gain(p,u,mu,sd,c,radius)
    for k,x in out.items():prove(u,x)
    return out
def check_math():
    r=np.random.default_rng(231200)
    x=np.linspace(0,24,4801);p=reflected(x);prove(x,p)
    assert (np.maximum(abs(p-10)-abs(x-10),abs(p-14)-abs(x-14))<1.e-9).all()
    for q in [np.minimum(x,p)-.01,np.maximum(x,p)+.01]:
        assert np.all((abs(q-10)>abs(x-10)+1.e-9)|(abs(q-14)>abs(x-14)+1.e-9))
    density=r.dirichlet(np.ones(25),size=300)
    prob=np.cumsum(density[:,::-1],axis=1)[:,:-1][:,::-1]
    u=r.uniform(0,24,len(prob))
    np.testing.assert_allclose(absolute_loss(prob)(u),np.sum(abs(np.arange(25)[None]-u[:,None])*density,axis=1),rtol=0,atol=1.e-9)
    z=risk_gain(prob,u,9.,6.,.62,abs(reflected(u)-u))
    prove(u,z)
    def g(x):
        a=absolute_loss(prob)(u)-absolute_loss(prob)(x)
        b=((x-u)*(prob.sum(1)-9)-.62*(x-u)*((u+x)*.5-9))/6
        return np.minimum(a,b)
    assert np.all(g(z)>=np.max([g(u+t*(reflected(u)-u)) for t in np.linspace(0.,1.,201)],axis=0)-1.e-7)
def run(tag):
    assert tag in ('original','extra','interview')
    d=dataset(tag);y=d.Y.sum(1);u=d.total
    v=views('dev')
    out=stack_output(d,lambda f:compute(v,f))
    with np.load(C/f'totals_{tag}.npz') as h:
        np.testing.assert_allclose(out['fixed'],h['proposed'],atol=1.e-8,rtol=0)
    table=tabscore(tag,y,out)
    for group,sel in [('auto',d.pid[d.idx]>=600),('manual',d.pid[d.idx]<600)]:
        if not sel.any():continue
        q=tabscore(tag,y[sel],{k:x[:,sel] for k,x in out.items()})
        for col in ['mae_gain','ccc_gain','joint']:table[group+'_'+col]=q[col]
    for k,x in out.items():
        h=(y>=10)&(y<=14)
        at=table.arm==k
        table.loc[at,'middle_det']=sum((abs(x[:,h]-y[h])-abs(u[:,h]-y[h])>1.e-8).ravel())
        table.loc[at,'beyond_nearest']=np.sum(abs(x-u)>abs(u-np.clip(u,10,14))+1.e-8)
        table.loc[at,'net_mae_vs_fixed']=(abs(out['fixed']-y)-abs(x-y)).mean()
        table.loc[at,'net_ccc_vs_fixed']=(ccc(y,x)-ccc(y,out['fixed'])).mean()
    np.savez_compressed(C/f'interval_{tag}.npz',**out)
    print(tag,table[['arm','mae_gain','ccc_gain','mid_gain','joint','auto_joint','beyond_nearest']].round(6).to_string(index=False),flush=True)
    return table
if __name__=='__main__':
    with threadpool_limits(1):
        check_math()
        ret=pd.concat([run(k) for k in ['original','extra','interview']],ignore_index=True)
        save(ret,'表366_最大保护区间与双风险决策的开发集对照')
