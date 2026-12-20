"""Paired diagnostics at a fixed total, restricted to models that excluded both respondents."""
from robust26 import *
from audit26 import aggregate
def swap(d,z):
    # Avoid using any model where the donor trained on the recipient or vice versa.
    b=d.full26;obs=[];result=[]
    for f in d.folds:
        i=f.row;j=f.rep
        y=d.Y[i];t=y.sum(1)
        assert not np.intersect1d(f.tr,f.te).size
        mat=(t[:,None]==t)&(d.auto[i,None]==d.auto[i])&(np.abs(f.s[:,None]-f.s)<=3.)
        a,c=np.where(np.triu(mat,1))
        if not len(a):continue
        df=pd.DataFrame(dict(i=i[a],j=i[c],rep=j))
        for k,idx in [('i',a),('j',c)]:
            df['p'+k]=z['previous'][j,i[idx],3]
            df['s'+k]=z['combined'][j,i[idx]].sum(-1)
            for label in ['model','sham']:
                df[label+k]=(b[label]-b['no_resid'])[j,i[idx],1]
        obs.append(df)
    l=pd.concat(obs)
    l['low']=np.minimum(l.i,l.j)
    assert (l.low==l.i).all()
    e=l.groupby(['i','j']).mean().reset_index()
    y=d.Y;t=y.sum(1);fat=y[:,3]
    for mode,g in groups24(d):
        for kind in ['total','sleep']:
            edge=(g[e.i]&g[e.j])
            if kind=='sleep':edge&=y[e.i,2]==y[e.j,2]
            for subset in ['all','different']:
                v=e[edge & ((fat[e.i]!=fat[e.j]) if subset=='different' else True)]
                if v.empty:continue
                ids=np.r_[v.i,v.j];base=np.r_[v.pi,v.pj];s=np.r_[v.si,v.sj]
                w=1./np.bincount(ids)[ids];label=fat[ids]
                bound=lambda a:np.clip(a,np.maximum(s-21.,0.),np.minimum(s,3.))
                for arm in ['model','sham']:
                    h=np.r_[v[arm+'i'],v[arm+'j']]
                    x=bound(base+h)-bound(base);r0=bound(base+np.roll(h,len(v)))-bound(base)
                    for rule in ['raw','equal']:
                        u,a=x,r0
                        if rule=='equal':
                            radius=np.minimum(np.abs(x),np.abs(r0))
                            u,a=np.sign(x)*radius,np.sign(r0)*radius
                        err=(bound(base)+a-label)**2-(bound(base)+u-label)**2
                        rec=aggregate(err,w,t[ids])
                        result.append(dict(stage=d.stage,mode=mode,condition=kind,subset=subset,arm=arm,rule=rule,
                                  n=len(np.unique(ids)),pairs=len(v),active=(np.abs(err[:len(v)])+np.abs(err[len(v):])>EPS).sum(),**rec))
    return result
def summary(d,out):
    rows=[];hs=[]
    for mode,g in groups24(d):
        y=d.Y[g];n=len(y);rng=np.random.default_rng(267074)
        w=rng.multinomial(n,np.ones(n)/n,9999)/n
        t=y.sum(-1);p={k:x[:,g].mean(0) for k,x in out.items()}
        def metrics0(a):
            def corr(t,x):
                ab=(w@x)*(w@t)
                return 2*(w@(x*t)-ab)/np.maximum(w@(x*x+t*t)-2*ab,1.e-10)
            v=a.sum(-1)
            return {'MAE':-w@np.abs(t-v),'RMSE':-np.sqrt(w@(v-t)**2),'CCC':corr(t,v),
                    'item_ccc':np.mean([corr(y[:,j],a[:,j]) for j in range(8)],0),'F_ccc':corr(y[:,3],a[:,3])}
        a=p['separate'];ma=metrics0(a);b0=met(y,a);mid=(t>=10)&(t<=14)
        for k in ['previous','locked','control_total','combined','sham','none','spread']:
            u=p[k];mu=metrics0(u);b=met(y,u)
            for m in ma:
                gain=(b0[m]-b[m])*(-1 if m in ('MAE','RMSE') else 1)
                lo,hi=np.quantile(ma[m]-mu[m],[.025,.975])
                rows.append(dict(stage=d.stage,mode=mode,n=n,arm='separate',ref=k,metric=m,gain=gain,lo=lo,hi=hi,draws=len(w)))
        b=p['previous'];ax=np.arange(n);ab=(np.abs(t-b.sum(-1))-np.abs(t-a.sum(-1)))
        for rule,del0 in [('two',np.stack(np.triu_indices(n,1),1)),('middle',ax[mid][None]),('top_two',np.argsort(-ab)[:2][None])]:
            ma,c=deleted(t,a.sum(1)[None],b.sum(1)[None],del0)
            ic=[deleted(y[:,j],a[:,j][None],b[:,j][None],del0)[1] for j in range(8)]
            f=ic[3];items=np.mean(ic,0)
            hs.append(dict(stage=d.stage,mode=mode,n=n,rule=rule,removed=del0.shape[1],sets=len(ma),
                    MAE=ma.min(),CCC=c.min(),items=items.min(),F=f.min(),two=((ma>EPS)&(c>EPS)).sum(),
                    three=((ma>EPS)&(c>EPS)&(items>EPS)).sum(),four=((ma>EPS)&(c>EPS)&(items>EPS)&(f>EPS)).sum()))
    return rows,hs
def run():
    res=[[],[],[]]
    for stage in ['original','extra']:
        d,z=raw(stage);out=study2(d,z,study(d,z))
        for t,a in zip(res,[swap(d,z),*summary(d,out)]):t.extend(a)
    for i,(lst,name) in enumerate(zip(res,['仅双方均未参与拟合时的同分疲劳增量互换','分开融合后平均预测的按人配对区间','分开融合后成对及整组删除的变化']),537):
        save(lst,'表'+str(i)+'_开发复核'+name)
    print(pd.DataFrame(res[0]).query('mode=="all" and stage=="extra" and rule=="equal" and subset=="all"')[['condition','arm','pairs','gain','low','high']].to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
