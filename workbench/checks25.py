"""Cap single-case impact and use corroboration from answers about activity and energy.
Hold the protected set fixed, compare fatigue-related support to generic text."""
from belief25 import *
from episodes25 import episodes
def echeck(v,f,e,keys=None):
    a,reg,signals=elicited(f,v);sg=a.s;u=a.u;cap=a.rad
    z=signals['semantic']
    conf={k:regression(orthogonal_gram(x,f),f,.7) for k,x in e.items() if k not in ['coverage','voice','function']}
    # Check the label against other responses; no label-conditioned statistic at inference.
    w0=sg*(z-u);q=distrib(reg['old'],f)
    prev=risk_gain(q,u,a.mu,a.sd,a.c,np.minimum.reduce([cap,np.maximum(0,w0-2.),np.full_like(u,a.sd/2.)]))
    shrunk=np.minimum(abs(prev-u),1.5)
    out={'primary':u,'last':prev,'capped':u+sg*shrunk}
    for name in ['old','energy']:
        if keys and not any(k.startswith(name+'__') for k in keys):continue
        k=reg[name]
        ma,mc,qa,qc=confidence(f,a,k)
        worst=ridge_influence(k,f,a)[1].mean(2).min(1)
        high=.5*(qa+qc)
        avg=.5*(high+worst)
        for channel,h in conf.items():
            prefix=name+'__'+channel+'__'
            if keys and not any(k.startswith(prefix) for k in keys):continue
            support=sg*(h-u)
            r=expit((.5*(w0+support)-1.5)/.75)
            l=expit((w0-1.5)/.75)*expit(support)
            def put(kind,delta):
                label=prefix+kind
                if not keys or label in keys:out[label]=u+sg*np.minimum(cap,delta)
            sm=1.5*expit(6*avg-1.5)
            pos=1.5*np.tanh(3*high.clip(0.))
            put('bounded',pos*r)
            put('agreement',sm*l)
            put('soft',sm*r)
            put('continuous',.5*shrunk+.5*sm*r)
            put('gradual',.5*shrunk+.5*pos*r)
    return out
if __name__=='__main__':
    with threadpool_limits(1):screen25('日常活动回答独立复核总分的开发删人检查',lambda v,f:echeck(v,f,episodes('dev')),428,'episodes')
