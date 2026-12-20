"""Decompose the two vetoes. Direct conditional residual distribution and bounded influence decisions."""
from base25 import *
from scipy.special import ndtr
def design(f,v,keys=None):
    B,P,G=features_for(v,f,['sound','semantics','words','response','person','physical','symptoms'])
    u=f.u
    z=regression(G['semantics'],f,.7)
    a=decision(f)
    H=P+G['sound']
    reg={'old':H+energy(f,True),'prior':H,'energy':H+energy(f),'simple':P,
         'voice':B+G['sound'],'person':B+G['person'],'symptom':B+G['symptoms'],
         'response':P+G['response'],'video':B+G['physical'],'text':B+G['words'],
         'balanced':P+.5*(G['person']+G['response'])}
    return a,z,reg
def confidence(f,a,k,beta=4):
    # Direct differences modelled with the continuous out-of-fold error as the target.
    n=len(f.tr);y=a.y;mu=a.mu;sd=a.sd
    e=y-f.pred;u=a.u;sg=a.s;c=a.c
    inv=solve(k[:n]+beta*np.eye(n),k[n:].T,assume_a='pos').T
    # A +/- 0.5 change smooths the absolute-error slope near zero.
    grad=np.clip(e/.5,-1.,1.)
    ma=(inv@grad)*sg
    mm=(inv@e+(1-c)*(u-mu))*sg/sd
    # Outcome ordinal thresholds preserve the same over- and underestimation events.
    p=distrib(k,f)
    loss=absolute_loss(p)
    qa=(loss(u)-loss(u+sg*.5))/.5
    qm=(p.sum(1)-mu-c*(u-mu))*sg/sd
    return ma,mm,qa,qm
def candidates(v,f,keys=None):
    a,z,reg=design(f,v)
    q=a.u;sg=a.s;rx=a.rad
    support=sg*(z-q)
    rel=expit((support-1.)/.75)
    p0=distrib(reg['old'],f);cap=np.minimum(rx,a.sd/2.)
    old=risk_gain(p0,q,a.mu,a.sd,a.c,np.minimum(cap,np.maximum(0,support-2.)))
    if hasattr(f,'v24'):np.testing.assert_allclose(old,f.v24,atol=1.e-7)
    out=dict(primary=q,last=old)
    for name,k in reg.items():
        if keys and not any(g.startswith(name+'__') for g in keys):continue
        ma,mm,qa,qm=confidence(f,a,k)
        # Continuous pooling of expected slopes. Saturate rather than concentrate at one score.
        for rule,(h,g) in {'ordinal':(qa,qm),'residual':(ma,mm),'average':(.5*(qa+ma),.5*(mm+qm))}.items():
            r=.5*(h+g)
            vote=np.maximum(r,0)
            bounded=np.minimum(rx,1.25*np.tanh(3*vote))
            for kind,delta in [('positive',bounded),('soft',bounded*rel),('continuous',np.minimum(rx,1.5*expit(6*r-1.5)*rel)),
                    ('loose',bounded*expit((support-2.)/.75)),
                    ('cautious',np.minimum(rx,np.tanh(4*np.maximum(0,np.minimum(h,g))))*rel)]:
                key='__'.join((name,rule,kind))
                if not keys or key in keys:out[key]=q+sg*delta
    return out
def rank(z):
    q=z.groupby('arm')[['mae_gain','ccc_gain','loo_mae','loo_ccc','better','effective','moves01']].min()
    a=z.query('stage=="original" and mode=="all"').set_index('arm')
    b=z.query('stage=="original" and mode=="auto"').set_index('arm')
    t=z.query('stage=="interview" and mode=="all"').set_index('arm')
    q['reps']=a.joint
    score=lambda x:np.sqrt(x.loo_mae.clip(lower=0)*x.loo_ccc.clip(lower=0))
    q['merit']=np.sqrt(score(a)*np.sqrt(score(t)*score(b)))
    q['marginal']=q[['mae_gain','ccc_gain']].min(axis=1)>1.e-8
    q['auto']=((t.loo_mae>0)&(t.loo_ccc>0)&(b.loo_mae>0)&(b.loo_ccc>0))
    q['ok']=(q.loo_mae>0)&(q.loo_ccc>0)&(q.moves01>=4)&(q.reps==3)
    return q.sort_values(['ok','marginal','merit','ccc_gain'],ascending=False)
def screen25(name,which,num,prefix):
    tabs=[]
    for tag in ['original','interview']:
        d=dev(tag);v=views('dev')
        bank=stack_output(d,lambda f:which(v,f))
        np.savez_compressed(S/(prefix+'_'+tag+'.npz'),**bank)
        tabs.append(screen(d,bank))
    z=pd.concat(tabs)
    save(z,'表'+str(num)+'_'+name)
    q=rank(z)
    print('ok',q.ok.sum(),'auto',q.auto.sum(),'margins',q.marginal.sum(),flush=True)
    print(q.head(5).round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):screen25('放宽总分筛选后概率与残差决策的删人检验',candidates,426,'spread')
