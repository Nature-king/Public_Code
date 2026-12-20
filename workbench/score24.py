"""A conditional total decision based on a forecast of all 24 thresholds.
Keep survival monotone and allow only changes which are safe for *any* middle-band outcome.
Compare a bounded risk rule against one that requires agreement of two forecasts.
"""
from sleep24 import *
from interval23 import distrib,absolute_loss,risk_gain,reflected,prove,check_math
from confirm23 import loo,residualize
from guard23 import mean_kernel
def energy(f,full=False):
    # Include the participant-specific predicted sleep, fatigue and free-time deviations.
    a,b=sleepviews(f)[-2:]
    j=[2,3] if not full else list(range(8))
    z=np.clip(np.vstack((a,b))[:,j]/a[:,j].std(0).clip(.05),-3.,3.)/np.sqrt(len(j))
    return z@z[:len(a)].T
def prob(K,f):
    # Kernel distribution of the outcome. Ridge penalty as in stage 23.
    return distrib(K,f)
def evidence(v,f,kind=None):
    n=len(f.tr);u=f.u;y=f.y.sum(1)
    B,P,G=features_for(v,f,['sound','semantics','words','response'])
    voice=G['sound'];aux=G['semantics']
    base=P+voice
    support=regression(aux,f,.7)
    cons=consensus(f.u,ordinal(base,f,4.),support,2.)
    score=prob(base,f)
    models={'previous':score}
    if kind is None or kind=='energy':models['energy']=prob(base+energy(f),f)
    if kind is None or kind=='item':models['item']=prob(base+energy(f,True),f)
    if kind is None or kind=='covariates':
        g=mean_kernel(v,f,['low','L4long','tone','L12long'],'basic')
        models['covariates']=prob(P+g,f)
    if kind is None or kind=='innovation':
        models['innovation']=prob(base+residualize(G['response'],f),f)
    if kind is None or kind=='lexical':
        models['lexical']=prob(base+residualize(G['words'],f),f)
    if kind is None or kind=='separate':
        models['separate']=prob(B+G['words']+G['response'],f)
    return models,support,cons
def risks(f,models,support,key=None):
    u=f.u;y=f.y.sum(1);mu=y.mean();sd=y.std();c=float(ccc(y,f.pred))
    sig=np.sign(np.clip(u,10.,14.)-u)
    maxr=abs(reflected(u)-u)
    proof=np.maximum(0.,sig*(support-u)-2.)
    # Nearest and reflected guarantees are identical for the protected outcome set.
    limit=np.minimum(proof,maxr)
    cap=np.minimum(limit,1.)
    radii={'bounded':cap,'adaptive':np.minimum(limit,sd/2)}
    if key is not None:radii={key.split('_')[2]:radii[key.split('_')[2]]}
    old=models['previous'];out={}
    for name,p in models.items():
        if key and name!=key.split('_')[0]:continue
        for strategy in (['single'] if name=='previous' else ['single','pooled','robust']):
            if key and key.split('_')[1]!=strategy:continue
            h=.5*(old+p) if strategy=='pooled' else p
            for k,r in radii.items():
                nm='_'.join([name,strategy,k])
                out[nm]=risk_gain(h,u,mu,sd,c,r)
                if strategy=='robust':
                    # Require support across views. Since both risks are concave with zero
                    # change at the origin, the shorter accepted step is non-harmful under both.
                    other=risk_gain(old,u,mu,sd,c,r)
                    out[nm]=u+sig*np.minimum(abs(out[nm]-u),abs(other-u))
                prove(u,out[nm])
    return out
def propose(v,f,key=None):
    models,support,cons=evidence(v,f,key.split('_')[0] if key else None)
    return dict(primary=f.u,last=cons,**risks(f,models,support,key))
def audit_score(d,bank):
    rows=[]
    y=d.Y.sum(1);u=bank['primary']
    for z in bank.values():guard(u,z)
    for group,sel in groups24(d):
        q=tabscore(d.stage,y[sel],{k:v[:,sel] for k,v in bank.items()})
        q['mode']=group
        a=loo(y,u,sel)
        for i,k in enumerate(q.arm):
            v=bank[k]
            e=(abs(u-y)-abs(v-y)).mean(0)[sel]
            q.loc[i,'loo_mae']=(e.sum()-e.max())/(len(e)-1)
            q.loc[i,'loo_ccc']=np.min(loo(y,v,sel)-a)
            q.loc[i,'paired']=np.sum(e>1.e-9)
            q.loc[i,'lost']=np.sum(e< -1.e-9)
        rows.append(q)
    return pd.concat(rows)
def merit(tab):
    a=tab.query('stage=="original" and mode=="all"').set_index('arm')
    b=tab.query('stage=="interview"').set_index('arm')
    c=tab.query('stage=="original" and mode=="auto"').set_index('arm')
    z=tab.groupby('arm')[['mae_gain','ccc_gain','loo_mae','loo_ccc']].min().add_prefix('min_')
    z['both_repeats']=a.joint
    z['eligible']=((z.min_mae_gain>0)&(z.min_ccc_gain>0)&(z.both_repeats==3)&(a.loo_ccc>0)&(a.loo_mae>0))
    # Balance error and concordance, 50% development, 25% for each within-development protocol check.
    val=lambda x:np.sqrt(x.mae_gain.clip(lower=0)*x.ccc_gain.clip(lower=0))
    z['merit']=np.sqrt(val(a)*np.sqrt(val(b)*val(c)))
    return z.sort_values(['eligible','merit'],ascending=False)
def run():
    check_math()
    t=[]
    for tag in ('original','interview'):
        d=data(tag);v=views('dev')
        bank=stack_output(d,lambda f:propose(v,f))
        np.testing.assert_allclose(d.v23,bank['last'],rtol=0,atol=1.e-8)
        np.savez_compressed(R/f'risk_{tag}.npz',**bank)
        t.append(audit_score(d,bank))
    a=pd.concat(t)
    save(a,'表398_总分逐人保护下的条件风险与双预测对照')
    h=merit(a)
    save(h.reset_index(),'表399_总分候选的事前筛选规则及开发排序')
    print(h.head().round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
