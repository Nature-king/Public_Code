"""Retrospective estimates for predictions fixed before this evaluation."""
from freeze27 import *
from audit26 import aggregate
from scipy.stats import binomtest
from itertools import combinations
def read():
    locked()
    with np.load(PATH) as z:out={k:z[k] for k in z.files if k!='s'};s=z['s']
    d,b,prev=at('official')
    for k in ['previous','primary','combined','later','r25']:np.testing.assert_allclose(prev[k][0],out[k][0],atol=1.e-8)
    np.testing.assert_allclose(d.folds[0].s,s,atol=1.e-7)
    return d.Y,s,out
def describe(y,a,b):
    t=y.sum(1);v=a.sum(1);p=b.sum(1)
    score=met(y,a);g=abs(p-t)-abs(v-t);mid=(t>=10)&(t<=14)
    return dict(**score,item_mae=abs(y-a).mean(),item_mse=((y-a)**2).mean(),improved=(g>EPS).sum(),hurt=(g< -EPS).sum(),mid_improved=(g[mid]>EPS).sum(),
            mid_hurt=(g[mid]< -EPS).sum(),mid_n=mid.sum(),same=(abs(g)<=EPS).sum(),
            share=max(g.max(),0.)/max(g.clip(0).sum(),EPS),max_delta=abs(v-p).max())
def gains(y,a,b):
    t=y.sum(1);v=a.sum(1);p=b.sum(1);mid=(t>=10)&(t<=14)
    h=abs(p-t)-abs(v-t);i=abs(b-y)-abs(a-y)
    base=met(y,b);f=met(y,a)
    return dict(**{k:(f[k]-x)*(1 if 'ccc' in k.lower() else -1) for k,x in base.items()},item_mse=((b-y)**2-(a-y)**2).mean(),item_mae=i.mean(),
            total_helped=sum(h>EPS),total_harmed=sum(h< -EPS),mid_harmed=sum(h[mid]< -EPS),mid_helped=sum(h[mid]>EPS),
            F_helped=sum(i[:,3]>EPS),F_harmed=sum(i[:,3]<-EPS))
def delete(y,a,b):
    t=y.sum(1);v=a.sum(1);p=b.sum(1);mid=(t>=10)&(t<=14)
    h=abs(p-t)-abs(v-t);i=abs(b-y)-abs(a-y)
    n=len(y);ix=np.arange(n);top=np.argsort(-h,kind='stable')
    rows=[]
    for rule,k in [('one',ix[:,None]),('two',np.array(np.triu_indices(n,1)).T),('top_1',top[:1][None]),('top_2',top[:2][None]),('middle',ix[mid][None])]:
        ma,c=deleted(t,v[None],p[None],k)
        temp=[deleted(y[:,j],a[:,j][None],b[:,j][None],k) for j in range(8)]
        item=np.mean([x[1] for x in temp],0);fm,fc=temp[3]
        rows.append(dict(rule=rule,sets=len(ma),count=k.shape[1],mae_min=ma.min(),ccc_min=c.min(),item_min=item.min(),F_min=fc.min(),F_mae_min=fm.min(),
           mae_wins=(ma>EPS).sum(),ccc_wins=(c>EPS).sum(),two=((ma>EPS)&(c>EPS)).sum(),
           three=((ma>EPS)&(c>EPS)&(item>EPS)).sum(),four=((ma>EPS)&(c>EPS)&(item>EPS)&(fc>EPS)).sum(),
           F_both=((fm>EPS)&(fc>EPS)).sum(),F_win=(fc>EPS).sum()))
    return rows
def paired(y,values,comparisons):
    rng=np.random.default_rng(270021)
    draws=9999;n=len(y);w=rng.multinomial(n,np.ones(n)/n,draws)/n
    def corr(t,x):
        ab=(w@t)*(w@x);return 2*(w@(t*x)-ab)/np.maximum(1.e-12,w@(t*t+x*x)-2*ab)
    def metrics(x):
        t=y.sum(1);a=x.sum(1);c=corr(y,x)
        return dict(MAE=-w@abs(t-a),RMSE=-np.sqrt(w@(t-a)**2),CCC=corr(t,a),item_ccc=c.mean(1),item_mae=-w@abs(y-x).mean(1),
              F_ccc=c[:,3],F_mae=-w@abs(y[:,3]-x[:,3]),F_mse=-w@((y[:,3]-x[:,3])**2))
    out={k:metrics(values[k]) for k in set(sum(([k,r] for k,r in comparisons),[]))}
    rows=[]
    for k,r in comparisons:
        a,b=values[k],values[r];g=gains(y,a,b)
        for label,s in out[k].items():
            u=s-out[r][label];lo,hi=np.quantile(u,[.025,.975])
            rows.append(dict(arm=k,ref=r,n=n,metric=label,gain=g[label],lo=lo,hi=hi,draws=draws))
    return rows
def exchange(y,s,out):
    a=y.sum(1);sl=y[:,2];F=y[:,3]
    result=[];allpairs=[]
    labels=[('model','none','joint'),('model','background','increment'),('background','none','voice'),('placebo','background','placebo'),
        ('target','background','direct'),('replay_separate','replay_none','replayed'),('replay_sham','replay_none','reference26'),('adaptive','none','adaptive')]
    for name in ('total','sleep'):
        group=(a[:,None]==a)&(np.abs(s[:,None]-s)<=3)&~np.eye(len(y),dtype=bool)
        if name=='sleep':group&=(sl[:,None]==sl)
        strict=exact_pairs(a,s,np.ones(len(a),bool),3.,groups=sl if name=='sleep' else None)
        for ty,pairs in [('strict',strict),('all',np.stack(np.where(np.triu(group,1)),axis=1))]:
            if ty=='strict':assert len(np.unique(pairs))==len(pairs)*2
            assert group[pairs[:,0],pairs[:,1]].all()
            for subset,m in [('all',pairs),('different',pairs[F[pairs[:,0]]!=F[pairs[:,1]]])]:
                if not len(m):continue
                weight=1./np.bincount(m.ravel())[m]
                for k,r,label in labels:
                    b0=out[r][m];own=out[k][m];total=b0.sum(-1)
                    np.testing.assert_allclose(own.sum(-1),total,atol=1e-7)
                    donor=b0+(own-b0)[:,::-1]
                    wrong=fixed(donor,total)
                    for rule in ('observed','equal','equal8'):
                        l,h=own,wrong
                        if rule=='equal8':l,h,_=match_projected(b0,own,wrong)
                        if rule=='equal':
                            x=own[:,:,3]-b0[:,:,3];z=wrong[:,:,3]-b0[:,:,3]
                            radius=np.minimum(abs(x),abs(z))
                            l=b0.copy();h=b0.copy()
                            l[:,:,3]+=np.sign(x)*radius;h[:,:,3]+=np.sign(z)*radius
                            l=fixed(l,total);h=fixed(h,total)
                            np.testing.assert_allclose(abs(l[:,:,3]-b0[:,:,3]),abs(h[:,:,3]-b0[:,:,3]),atol=1e-7)
                        err=(h[:,:,3]-F[m])**2-(l[:,:,3]-F[m])**2
                        raw=err.mean(1);hits=(raw>EPS).sum();loss=(raw< -EPS).sum()
                        rec=dict(condition=name,pairs_type=ty,subset=subset,feature=label,rule=rule,arm=k,ref=r,
                              pairs=len(m),people=np.unique(m).size,active=(abs(raw)>EPS).sum(),wins=hits,losses=loss,ties=len(m)-hits-loss)
                        # Weight people equally and resample primary-score clusters jointly.
                        if rule=='equal' or (rule=='observed' and subset=='all'):
                            q=aggregate(err.ravel(),weight.ravel(),a[m].ravel())
                            result.append({**rec,**q})
                        allpairs.append({**rec,'gain':(err*weight).sum()/weight.sum(),'absolute_gain':((abs(h[:,:,3]-F[m])-abs(l[:,:,3]-F[m]))*weight).sum()/weight.sum()})
    return allpairs,result
def run():
    y,s,raw0=read();out={k:v[0] for k,v in raw0.items()}
    baseline=out['previous']
    main=['primary','previous','combined','replay_previous','replay_separate','replay_sham','protected_separate','model','background','none','flip','placebo','items_plain','total_previous']
    comparisons=[('model',x) for x in out if x!='model']+[(k,b) for k in ['previous','combined','replay_previous','replay_separate','replay_sham','protected_separate'] for b in ['primary','previous'] if b!=k]+[('replay_separate','replay_previous'),('replay_sham','replay_previous')]
    tables=[[] for i in range(6)]
    for k,v in out.items():
        tables[0].append(dict(arm=k,**describe(y,v,baseline)))
        for j in range(8):
            col=y[:,j];u=v[:,j];e=baseline[:,j]
            tables[1].append(dict(arm=k,item=j,MAE=abs(col-u).mean(),MSE=((col-u)**2).mean(),CCC=cc(col,u),
                        dMAE=(abs(col-e)-abs(col-u)).mean(),dCCC=cc(col,u)-cc(col,e)))
        if k not in main:continue
        for index,x in enumerate([*raw0[k],raw0[k].mean(0)]):
            tables[2].append(dict(arm=k,layout=str(index) if index<5 else 'mean',**describe(y,x,baseline)))
        for lo,hi in [(0,4),(5,9),(10,14),(15,24)]:
            g=(y.sum(1)>=lo)&(y.sum(1)<=hi)
            if g.any():
                a=abs(v[g].sum(1)-y[g].sum(1));b=abs(baseline[g].sum(1)-y[g].sum(1))
                tables[3].append(dict(arm=k,low=lo,high=hi,n=g.sum(),MAE=a.mean(),dMAE=(b-a).mean(),hurt=(a>b+EPS).sum(),
                           helped=(a<b-EPS).sum(),max_harm=(a-b).max(),bias=(v[g].sum(1)-y[g].sum(1)).mean()))
    for k,b in comparisons:
        a=out[k];ref=out[b]
        tables[4].append(dict(arm=k,ref=b,**gains(y,a,ref)))
        for j in delete(y,a,ref):tables[5].append(dict(arm=k,ref=b,**j))
    tables.append(paired(y,out,comparisons));tables.extend(exchange(y,s,out))
    for i,(v,name) in enumerate(zip(tables,['锁定与重放各项总览','八条目与同一第24轮对照','五种分折轮换检查','按分数段统计','逐项移除及基线增益','删除一人两人及中间组','按人配对重抽区间','同分互换含两种等幅标准','同分互换按总分整组重抽']),573):
        save(v,'表'+str(i)+'_官方回顾'+name)
    print(pd.DataFrame(tables[0]).query('arm in @main').iloc[:,[0,1,2,3,4,5,6,8,11,12,14]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
