"""Fold consensus, directional gains under L1 and concordance, and a bounded update. No training on held responses."""
from replay27 import *
from interval23 import absolute_loss
from scipy.special import expit
def limits(a,b):
    l=np.maximum(np.minimum(a,reflected(a)),np.minimum(b,reflected(b)))
    h=np.minimum(np.maximum(a,reflected(a)),np.maximum(b,reflected(b)))
    return l,h
def policy(a,b,locked,prior25,fused,head,mu,rho,sd):
    # p is a full-model anchor or one fitted split; the remaining models advise it.
    p=b;sg=np.sign(p.clip(10,14)-p)
    delta=lambda x:sg*(x-p)
    def positive(z):return z.clip(0,2.)
    def trim(x):return np.sort(x,axis=0)[len(x)//6:len(x)-len(x)//6].mean(0)
    base=prior25['primary'];vote=prior25['r25'];r24=prior25['previous'];q=prior25['combined']
    avg_res=.5*(vote-base+q-base);d0=delta(locked)
    # Gate by amount of support for moving away from each peer's own base.
    trust=np.clip(sg*avg_res.mean(0),0,1)
    bel=sg*(vote-base)
    supported=np.mean(bel>.099,axis=0);within=(sg*(q-base)>.099).mean(0)
    step=np.clip(sg*(r24.mean(0)-locked),0.,1.)*trust
    old=locked+sg*np.where(step>=.10,step*.5,0.)
    prev=np.maximum(0.,d0)
    consensus=positive(delta(trim(fused)))
    votes=positive(delta(trim(q)))
    center=positive(delta(np.median(r24,axis=0)))
    raw=positive(delta(r24.mean(0)))
    rel=np.minimum(1.,raw/(r24.std(0)+.25))
    # Two approximations of conditional expected gain: empirical peer distribution and conditional model distributions.
    def mean(keys):return np.mean([head[k] for k in keys],axis=0)
    m1=mean(['base','temporal']);m2=mean(['items','flex']);m3=mean(['speech','language','separate'])
    def score(h):
        u=h.mean(0)
        fn=absolute_loss(u)
        mae=2*(fn(p)-fn((p+sg*.5).clip(0,24)))
        co=sg*(u.sum(1)-mu-rho*(p-mu+sg*.25))/sd
        return np.minimum(mae,co)
    avg=score(.5*m1+.25*(m2+m3))
    prob=np.minimum(np.maximum(avg,0.)*3.,1.)
    good=np.mean([score(m)>0 for m in [m1,m2,m3]],axis=0)
    sem=np.median([delta(head[k].mean(0)) for k in ['semantic','time_hint','words','answers','nonverbal']],axis=0)
    signal=expit((sem-2)/.75)
    near=np.clip(sg*(avg_res.mean(0)-np.sign(sg)*avg_res.std(0)*.5),0,1)
    resc=positive(sg*avg_res.mean(0))
    def correct(x):return protected(x,a,b)
    # Set the head to zero when the current score is within the protected band.
    options=dict(previous=p,locked=locked,weighted=old,naive=fused.mean(0),plain24=r24.mean(0),
           half=.5*(p+fused.mean(0)),median=np.median(fused,axis=0),trim=trim(fused),
           supported=p+sg*np.maximum(prev,.5*consensus*trust),
           movement=p+sg*np.maximum(prev,.5*center*supported),
           consistent=p+sg*np.maximum(prev,.5*consensus*near),
           reliable=p+sg*np.maximum(prev,.5*consensus*within),
           shrink=p+sg*np.maximum(prev,.5*raw*rel*trust),
           robust=p+sg*np.maximum(prev,.5*resc*signal),
           approval=p+sg*np.maximum(prev,.5*consensus*prob*signal),
           joint=p+sg*np.maximum(prev,.5*consensus*prob*trust),
           two_heads=p+sg*np.maximum(prev,.5*consensus*good*supported),
           limited=p+sg*np.maximum(prev,.5*np.minimum(trust,prob)*signal),
           direct=p+sg*np.maximum(prev,.5*prob*signal),
           veto=p+sg*positive(delta(old))*good,
           discharge=p+sg*.5*(prev+simple_np(resc,trust,consensus)),
           replay_anchor=(old+trim(fused))*.5)
    return {k:correct(x) for k,x in options.items()}
def simple_np(resc,trust,consensus):return np.minimum(resc,consensus)*trust
def moments(y,cv):
    v=y.sum(1);return [v.mean(),float(cc(v,cv.sum(1))),v.std()]
def totals(d,z):
    new=step26(z);v={k:z[k].sum(-1) for k in ['primary','previous','r25','combined']}
    with np.load(T/f'{d.stage}_heads2.npz') as h:heads=dict(h)
    r=d.reps;out={}
    vals=stack_output(d,lambda f:dict(m=np.tile(moments(f.y,f.cv),(len(f.te),1))))['m']
    for i in range(r):
        g=np.arange(r)!=i
        choices=policy(v['primary'][i],v['previous'][i],v['combined'][i],{k:x[g] for k,x in v.items()},
             new[g],{k:x[g] for k,x in heads.items()},*vals[i].T)
        np.testing.assert_allclose(new[i],choices['weighted'],atol=1.e-8,rtol=0)
        for k,x in choices.items():out.setdefault(k,[]).append(x)
    return {k:np.stack(x) for k,x in out.items()}
def detail(y,x,b):
    m=len(y);mid=(y>=10)&(y<=14)
    err=abs(y-b)-abs(y-x);mass=err.mean(0)
    ix=np.arange(m)[:,None];ma,c=deleted(y,x,b,ix)
    cx=cc(y,x);cb=cc(y,b);gain=(cx-cb).mean()
    delta=cc(y[~mid],x[:,~mid])-cc(y[~mid],b[:,~mid])
    top=np.argsort(-mass)[:2][None];m2,c2=deleted(y,x,b,top)
    return dict(MAE=abs(x-y).mean(),RMSE=np.sqrt(((x-y)**2).mean(1)).mean(),CCC=cx.mean(),
          mae=err.mean(),ccc=gain,helped=(mass>EPS).sum(),harmed=(mass< -EPS).sum(),
          max_share=max(0.,mass.max())/mass.clip(0).sum().clip(EPS),gain_both=((err.mean(1)>EPS)&(cx-cb>EPS)).sum(),
          loo_mae=ma.min(),loo_ccc=c.min(),joint=((ma>EPS)&(c>EPS)).sum(),top2_mae=m2[0],top2_ccc=c2[0],
          outside=err[:,~mid].mean(),outside_ccc=delta.mean(),middle=abs(x-y)[:,mid].mean(),
          middle_worse=(mass[mid]<-EPS).sum(),middle_n=mid.sum(),middle_better=(mass[mid]>EPS).sum())
def assess(d,q):
    rows=[]
    for mode,g in groups24(d):
        y=d.Y[g].sum(1)
        for k,x in q.items():
            a=x[:,g];b=q['previous'][:,g]
            for which in ('each','pooled'):
                if which=='pooled':a=a.mean(0,keepdims=True);b=b.mean(0,keepdims=True)
                rows.append(dict(stage=d.stage,mode=mode,n=len(y),aggregation=which,arm=k,**detail(y,a,b)))
    return rows
def run():
    res=[]
    for name in ('original','extra'):
        d,z=raw(name);t=totals(d,z);res.extend(assess(d,t));write_once('totals_'+name+'.npz',t)
    save(res,'表565_开发按总分条件收益与跨折共识保护的删人对照')
    x=pd.DataFrame(res).query('stage=="extra" and mode=="all" and aggregation=="pooled"')
    print(x.sort_values('loo_ccc',ascending=False)[['arm','mae','ccc','loo_mae','loo_ccc','outside','outside_ccc']].head().round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
