"""Multiple observations of a subject as corroboration; separate training case influence
using exact kernel-ridge deletion and regularized conditional risk forecasts."""
from spread25 import *
from guard23 import orthogonal_gram
def elicited(f,v):
    a,z,reg=design(f,v);n=len(f.tr)
    def gram(name):return orthogonal_gram(v[name],f)
    vec={k:gram(k) for k in ['polar','stance','evidence','clinical','selftext','alt','e5','bge','av','deep','w2v','low','L4long','pacing','react']}
    def fit(k):return regression(k,f,.7)
    signals={k:fit(vec[k]) for k in vec}
    def votes(j):return np.median([signals[k] for k in j],axis=0)
    agree=dict(semantic=z,voices=votes(('polar','stance','evidence','low','L4long')),
          text=votes(('polar','stance','evidence','selftext','alt')),
          clinical=votes(('polar','stance','evidence','clinical','e5','bge','selftext')),
          language=votes(('clinical','alt','bge','e5','selftext')),
          people=votes(('polar','stance','evidence','av','deep','w2v','low')),
          fusion=votes(signals))
    for label in ['stance','polar','evidence','selftext']:agree[label]=signals[label]
    return a,reg,agree
def ridge_influence(k,f,a):
    # Analytical deletion of each kernel ridge training example at fixed feature map.
    n=len(a.y);e=a.y-f.pred
    labels=np.column_stack((np.clip(e/.5,-1,1),e/a.sd))
    A=k[:n]+4.*np.eye(n);inv=solve(A,np.eye(n),assume_a='pos')
    coef=inv@labels;hat=k[n:]@inv
    utility=hat@labels;utility[:,1]+=(1.-a.c)*(a.u-a.mu)/a.sd
    utility*=a.s[:,None]
    change=a.s[:,None,None]*hat[:,:,None]*(coef/np.diag(inv)[:,None])
    removed=utility[:,None]-change
    return utility,removed
def share(f,v,keys=None):
    a,reg,confirm=elicited(f,v)
    u=a.u;sg=a.s;cap=a.rad
    p=distrib(reg['old'],f);h=sg*(confirm['semantic']-u)
    old=risk_gain(p,u,a.mu,a.sd,a.c,np.minimum.reduce([cap,np.maximum(0,h-2.),np.full_like(u,a.sd/2.)]))
    out=dict(primary=u,last=old)
    for name in ['energy','old','prior']:
        if keys and not any(x.startswith(name+'__') for x in keys):continue
        K=reg[name];nom,jack=ridge_influence(K,f,a)
        ma,mm,qa,qm=confidence(f,a,K)
        np.testing.assert_allclose(nom,np.c_[ma,mm],atol=1.e-8)
        q=.5*(qa+qm);t=jack.mean(2).min(1)
        bottom=.5*(t+q)
        for label,w in confirm.items():
            prefix=name+'__'+label+'__'
            if keys and not any(x.startswith(prefix) for x in keys):continue
            state=sg*(w-u)
            r=expit((state-1.)/.75)
            # Smooth support against a two point difference, with a soft rather than binary cutoff.
            rr=expit((state-2.)/.75)
            def put(n,step):
                if (not keys) or prefix+n in keys:out[prefix+n]=u+sg*np.minimum(cap,step)
            # shift under fixed response-margin & a bounded-score cap.
            positive=lambda z:1.5*np.tanh(3*np.maximum(z,0.))
            soft=lambda z:1.5*expit(6*z-1.5)
            put('delete',positive(t)*r)
            put('pool',positive(bottom)*r)
            put('smooth',soft(bottom)*r)
            put('blend',.5*(soft(bottom)*r+np.minimum(abs(old-u),1.5)))
            put('single',positive(q)*rr)
            put('robust',positive(bottom)*rr)
    return out
if __name__=='__main__':
    with threadpool_limits(1):screen25('重算训练个体影响与多种访谈信号的交叉复核',lambda v,f:share(f,v),427,'belief')
