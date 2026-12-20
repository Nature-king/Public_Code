"""Learn an influence-resistant combination by constraining the loss after each deletion.
The CCC lower bound uses the unaltered denominator as scale, so the sign test is exact.
"""
from checks25 import *
from scipy.optimize import minimize
from interval23 import prove
NAMES=['capped','speech','energy','answers','voice','pooled','evidence','activity','outcome','smooth','context','breadth']
def raw(v,f,e):
    # Evaluate this fixed basis rather than search among the score, semantic and episode families.
    a,k,h=elicited(f,v);s=a.s;u=a.u;cap=a.rad
    p=distrib(k['old'],f)
    z=s*(h['semantic']-u)
    old=risk_gain(p,u,a.mu,a.sd,a.c,np.minimum.reduce([cap,np.maximum(0,z-2.),np.full_like(u,a.sd/2.)]))
    if hasattr(f,'v24'):np.testing.assert_allclose(f.v24,old,atol=1.e-8)
    initial=np.minimum(abs(old-u),1.5)
    parts={}
    for name in ['old','energy']:
        ma,mc,qa,qc=confidence(f,a,k[name])
        worst=ridge_influence(k[name],f,a)[1].mean(2).min(1)
        high=.5*(qa+qc);avg=.5*(high+worst)
        parts[name]=NS(single=1.5*np.tanh(3*high.clip(0.)),pool=1.5*np.tanh(3*avg.clip(0.)),soft=1.5*expit(6*avg-1.5))
    first=parts['old'];twin=parts['energy']
    def ep(key):return s*(regression(orthogonal_gram(e[key],f),f,.7)-u)
    def trust(x,margin=1.):return expit((x-margin)/.75)
    nli=trust(.5*(z+ep('nli')),1.5)
    act=trust(.5*(z+ep('routine')),1.5)
    emp=s*(h['polar']-u)
    r=[initial,first.single*trust(z,2.),twin.pool*trust(emp),
       first.single*nli,twin.single*act,twin.pool*trust(z,2.),first.single*trust(emp,2.),
       first.soft*act,first.soft*nli,first.soft*trust(z),first.soft*trust(s*(h['voices']-u)),
       twin.soft*trust(s*(h['clinical']-u))]
    x=s[:,None]*np.minimum(np.column_stack(r),cap[:,None])
    return dict(stages=x,primary=f.u,last=old)
def regime(d,bank):
    res=[];y=d.Y.sum(1);u=bank['primary'];x=bank['stages']
    for name,sel in groups24(d):res.append((d.stage+name,y[sel],u[:,sel],x[:,sel]))
    return res
def terms(y,u,x,drop=True):
    n=len(y);reps=len(u);m=x.shape[2]
    def mean(v):
        t=v.sum(1,keepdims=True)
        return (t-v)/(n-1) if drop else t/n
    mu=mean(y[None]);cov=mean(y*u)-mean(u)*mu
    den=mean(u*u+y*y)-2*mu*mean(u)
    c=2*cov/den
    h=mean(x)
    corr=mean(x*y[None,:,None])-mu[...,None]*h
    coef=2*(corr-c[...,None]*(mean(x*u[...,None])-mu[...,None]*h))/den[...,None]
    med=coef.mean(0)
    sq=np.mean((c/den)[...,None,None]*mean(x[:,:,:,None]*x[:,:,None,:]),0)
    err=y-u
    def apply(w):
        e=err-x@w
        gain=mean(abs(err)-abs(e)).mean(0)
        grad=mean(np.sign(e)[:,:,None]*x).mean(0)
        nu=sq@w;cc=(med-nu)@w
        return np.r_[gain,10*cc],np.concatenate((grad,10*(med-2*nu)),0)
    return apply
def fit(ds,degree=.01,spread=.35,drop=True,names=None):
    entries=ds if names is None else [v for v in ds if v[0] in names]
    parts=[terms(*a[1:],drop) for a in entries]
    width=len(NAMES)
    init=np.ones(width)/width
    # Give equal prior mass to bounded and more diffuse corrections.
    def loss(z):
        w=z[:-1];t=z[-1]
        return -t+degree*np.sum((w-init)**2),np.r_[2*degree*(w-init),-1]
    caps=[]
    for _,_,_,x in entries:
        dx=np.abs(x).mean(0);r=dx.sum(0,keepdims=True)
        caps.append(spread*r-dx)
    cap=np.concatenate(caps)
    def gain(z):
        vals=[a(z[:-1]) for a in parts]
        g=np.concatenate([v[0] for v in vals]);jac=np.concatenate([v[1] for v in vals])
        return np.r_[g-z[-1],cap@z[:-1]],np.vstack((np.column_stack((jac,-np.ones(len(g)))),
                                                          np.column_stack((cap,np.zeros(len(cap))))))
    result=minimize(loss,np.r_[init,-.1],method='SLSQP',jac=True,
       bounds=[(0,1)]*width+[(-1.,1.)],constraints=[{'type':'eq','fun':lambda z:z[:-1].sum()-1,'jac':lambda z:np.r_[np.ones(width),0.]},
       {'type':'ineq','fun':lambda z:gain(z)[0],'jac':lambda z:gain(z)[1]}],
       options={'ftol':1.e-9,'maxiter':150})
    w=result.x[:-1]
    assert abs(w.sum()-1)<1.e-5
    return w/w.sum(),result.x[-1],bool(result.success)
def audit_solver(ds):
    w=np.ones(len(NAMES))/len(NAMES)
    for name,y,u,x in ds:
        calc=terms(y,u,x)
        val,j=calc(w)
        for i in range(len(w)):
            dx=np.eye(len(w))[i]*1e-6
            np.testing.assert_allclose((calc(w+dx)[0]-calc(w-dx)[0])/2.e-6,j[:,i],atol=1.e-5)
        p=u+x@w
        assert abs(p-u).max()<=1.5+1.e-8
        for ix in range(len(y)):
            cl=np.arange(len(y))!=ix;v=y[cl];s=u[:,cl];z=p[:,cl]
            gain=(abs(v-s)-abs(v-z)).mean()
            dw=lambda q:(q*q+v*v).mean(1)-2*q.mean(1)*v.mean()
            cc=10*np.mean((ccc(v,z)-ccc(v,s))*dw(z)/dw(s))
            np.testing.assert_allclose([val[ix],val[ix+len(y)]],[gain,cc],atol=1e-8)
def build_bank(d):
    path=S/(d.stage+'_pool.npz')
    if path.exists():
        with np.load(path) as z:return dict(z)
    v=views('dev');e=episodes('dev')
    b=stack_output(d,lambda f:raw(v,f,e))
    np.savez_compressed(path,**b)
    return b
def train():
    g={k:build_bank(dev(k)) for k in ('original','interview')}
    ds=sum([regime(dev(k),v) for k,v in g.items()],[])
    audit_solver(ds)
    weights={'uniform':np.ones(len(NAMES))/len(NAMES)}
    records=[]
    for label,lam,cap,drop in [('delete',.01,.35,True),('average',.01,.35,False),('free',.01,1.,True),('shrink',.05,.35,True),('dispersed',.01,.25,True)]:
        w,t,ok=fit(ds,lam,cap,drop)
        weights[label]=w
        records.append(dict(rule=label,margin=t,solved=ok,**dict(zip(NAMES,w))))
    save(records,'表430_计入删人风险和改分集中程度的权重估计')
    tabs=[]
    for tag,a in g.items():
        h={k:a['primary']+a['stages']@w for k,w in weights.items()}
        tabs.append(screen(dev(tag),dict(primary=a['primary'],last=a['last'],capped=a['primary']+a['stages'][:,:,0],**h)))
    z=pd.concat(tabs);save(z,'表431_删人约束组合与均值训练的开发比较')
    np.savez_compressed(S/'weight.npz',**weights)
    print(pd.DataFrame(records).iloc[:,[0,1,2]].round(6))
    print(z.query("arm=='delete'").iloc[:,[0,1,8,9,10,11,12,14,15,17,18,19]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):train()
