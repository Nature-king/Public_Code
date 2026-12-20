"""Conditional benefit of an additional unit of score adjustment. Only training-fold OOF errors enter the fit."""
from base26 import *
from channels26 import load
from score24 import energy
from guard23 import normalized
@lru_cache(None)
def signals(level):
    assert level in ['dev','full']
    pid=data26('original').pid
    if level=='full':
        keys=groups('source');pid=np.r_[pid,keys[~np.isin(keys,pid)]]
    g=dict(load(level))
    for q,name in [('win_av','winA'),('win_av','winV'),('chunk416','c4')]:
        x=load_view(pid,q,name).reshape(len(pid),4 if name=='c4' else 8,-1)
        t=np.linspace(-1,1,x.shape[1])
        g[name]=np.column_stack([x.mean(1),np.einsum('i,nip->np',t,x)/(t@t),x.std(1)])
    for file,k in [('stats_rich','stats'),('mfcc','mfcc')]:g[k]=load_view(pid,file,k)
    x=views(level);g.update({k:x[k] for k in ['e5','clinical','alt','polar','evidence','low','av','tone','stance','deep','selftext','w2v']})
    return g
def kernels(f,level):
    g=signals(level)
    def comb(names):return np.mean([orthogonal_gram(g[k],f) for k in names],0)
    group={
        'day':comb(['energy','meaning','expression','polarity','stress']),
        'trajectory':comb(['progress','topic','tempo','course']),
        'window':comb(['winA','winV','c4','mfcc','stats']),
        'answer':comb(['polar','stance','evidence','selftext']),
        'text':comb(['e5','clinical','alt']),
        'signal':comb(['av','deep','low','tone','w2v'])}
    group['joint']=np.mean(list(group.values()),0)
    return group
def base(f,level):
    n=len(f.tr);a=decision(f);u=f.u;y=a.y
    val=np.r_[f.pred,u];z=(val-f.pred.mean())/f.pred.std()
    step=np.column_stack([np.ones_like(z),z,np.maximum(0,z),np.maximum(0,5-val)/4,np.maximum(0,val-12)/4])
    prior=step@step[:n].T
    err=y-f.pred
    # Estimate directional average of the absolute loss and the conditional CCC derivative.
    w=np.array([1.,-1.])
    lab=np.column_stack((np.clip(2*err,-1,1),abs(err[:,None])-abs(err[:,None]-w),err/a.sd))
    sg=a.s;ii=np.arange(len(u));j=(sg<0).astype(int)
    k=kernels(f,level)
    r={}
    for key,G in k.items():
        for name,K in [('res',prior+3*G),('item',prior+energy(f,True)+3*G)]:
            Q=fit_kernel(K,lab,6.)
            loss=.5*(sg*Q[:,0]+Q[ii,1+j])
            cc=sg*(Q[:,3]+(1-a.c)*(u-a.mu)/a.sd)
            r[key+'_'+name]=np.stack([loss,cc],1)
    return r
def proposals(f,b):
    Y=f.y.sum(1)
    u=f.u;sg=np.sign(np.clip(u,10,14)-u)
    out={'r24':f.v24,'later':f.z25,'half':.5*(f.v24+f.z25)}
    # A held-out respondent is never required to have triggered a past rule.
    keys=['day','trajectory','window','answer','text','signal']
    for typ in ['res','item']:
        x=np.stack([b[k+'_'+typ] for k in keys])
        for name,h in [('joint',b['joint_'+typ]),('median',np.median(x,axis=0)),
                       ('new',x[:3].mean(0)),('agree',np.minimum(x[:3].mean(0),x[3:].mean(0))),
                       ('old',x[3:].mean(0)),('conservative',np.quantile(x,.25,axis=0))]:
            a,beta=h.T
            if name=='old':pass
            mag=np.clip(np.minimum(a,beta)*2.5,0,1)
            extra=np.where(mag>=.1,mag,0.)
            # Move to the stronger of an existing adjustment or a corroborated small adjustment.
            z=lock(f,u+sg*np.maximum(abs(f.z25-u),extra))
            out[name+'_'+typ]=z
            # Check whether replacing, rather than augmenting, the previous update helps.
            out[name+'_'+typ+'_alone']=lock(f,u+sg*extra)
    return out
def screen26():
    rows=[]
    for tag in ('original','interview'):
        d=data26(tag)
        def one(f):return proposals(f,base(f,'dev'))
        z=stack_output(d,one)
        for x in z.values():checkscore(d,x)
        np.savez_compressed(T/(tag+'_score.npz'),**z)
        rows.append(scorecard(d,z))
    q=pd.concat(rows)
    save(q,'表483_总分条件收益融合与替换的开发对照')
    v=q.query('mode!="manual"').groupby('arm')[['mae_gain','ccc_gain','loo_mae','loo_ccc','top2_removed','outer','positive_n']].min()
    print(floats(v.sort_values('loo_mae',ascending=False).head()))
if __name__=='__main__':
    with threadpool_limits(1):screen26()
