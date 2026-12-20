"""Development only after table 524. Aggregate the fatigue term separately from the total step."""
from trust26 import *
from audit26 import triple
def study(d,z):
    def peers(x):return (x.sum(0,keepdims=True)-x)/(len(x)-1)
    totals=proposals(d,z)
    a=z['combined'];p=z['previous'];v=z['no_gate']
    s=totals['weighted'];u=totals['locked']
    r=np.where(d.auto,totals['strong'],s)
    for j in [s,u,r]:checkscore(d,j)
    # Preserve the original fatigue decision, softly share evidence across fits, or simply average everything.
    stable=.5*(a+peers(a));plain=.5*(p+peers(p))
    def substitute(x,h,t):
        y=x.copy();y[:,:,3]=h
        return fixed(y,t)
    consensus0=peers(a[:,:,3])
    half=.5*(a[:,:,3]+consensus0)
    disagreement=(v[:,:,3]-a[:,:,3])*(consensus0-a[:,:,3])>0
    share=np.where(disagreement,(a[:,:,3]+v[:,:,3]+consensus0)/3,half)
    def transport(x,b,t):return fixed(x,t) if b is None else substitute(x,b,t)
    out=dict(primary=z['primary'],previous=p,locked=a,earlier=z['later'],control=fastproj(plain,protected(.5*(totals['previous']+peers(totals['previous'])),z['primary'].sum(-1),totals['previous'])),
       control_total=fastproj(plain,s),same_total=fastproj(p,s),only_total=fixed(a,s),
       profile=substitute(a,half,u),combined=transport(a,half,s),conditional=transport(a,share,s),
       split=transport(a,half,r),strong=transport(a,half,totals['strong']),
       average=fastproj(stable,s),blend_gate=transport(a,.5*(a[:,:,3]+v[:,:,3]),s),
       contrast=substitute(a,a[:,:,3]+.5*(peers(d.full26['model'][:,:,1]-d.template[:,:,1])-
                                               (d.full26['model'][:,:,1]-d.template[:,:,1])),s))
    for k,x in out.items():
        if k!='primary':checkscore(d,x.sum(2))
    return out
def check_records(d,z):
    rows=[]
    for nm in ['previous','primary','locked','control_total','only_total']:
        for group,g in groups24(d):
            y=d.Y[g];t=y.sum(1);p=z['combined'][:,g];b=z[nm][:,g]
            mid=(t>=10)&(t<=14);m=len(t)
            for key,ix in [('one',np.arange(m)[:,None]),('two',np.column_stack(np.triu_indices(m,1))),('middle',np.where(mid)[0][None])]:
                ma,c=deleted(t,p.sum(-1),b.sum(-1),ix)
                diffs=[deleted(y[:,i],p[:,:,i],b[:,:,i],ix)[1] for i in range(8)]
                ic=np.mean(diffs,axis=0);fc=diffs[3]
                rows.append(dict(stage=d.stage,mode=group,n=m,base=nm,omit=key,sets=len(ma),mae_min=ma.min(),ccc_min=c.min(),
                       item_min=ic.min(),F_min=fc.min(),both=((ma>EPS)&(c>EPS)).sum(),
                       three=((ma>EPS)&(c>EPS)&(ic>EPS)).sum(),four=((ma>EPS)&(c>EPS)&(ic>EPS)&(fc>EPS)).sum()))
    return rows
def run():
    tables=[[] for _ in range(9)]
    for tag in ['original','extra']:
        d,z=raw(tag);arr=study(d,z)
        np.savez_compressed(T/f'candidate_{tag}.npz',**arr)
        s={k:p.sum(2) for k,p in arr.items()};q=scorecard(d,s)
        for t,h in zip(tables,(*endpoints(d,arr),per_arm(d,arr),check_records(d,arr),triple(d,{**arr,'later':arr['earlier'],'r25':z['r25']}),q.to_dict('records'))):t.extend(h)
        # Same per-person computation budget, aggregate predictions and only then compute metrics.
        pred={k:a.mean(0,keepdims=True) for k,a in arr.items()}
        for t in ['primary','previous','locked','control_total','combined']:
            for mode,g in groups24(d):
                y=d.Y[g];w=pred[t][:,g];u=w.sum(-1);m=y.sum(1);mid=(m>=10)&(m<=14)
                def check0(ref):return max(0.,max((abs(u-k)-abs(pred[ref][:,g].sum(-1)-k)).max() for k in range(10,15)))
                tables[-1].append(dict(stage=d.stage,mode=mode,n=g.sum(),arm=t,MAE=abs(m-u).mean(),CCC=cc(m,u).mean(),RMSE=np.sqrt(np.mean((m-u)**2)),
                   item_ccc=macro_ccc(y,w),F_ccc=cc(y[:,3],w[:,:,3]).mean(),F_mae=abs(y[:,3]-w[:,:,3]).mean(),
                   middle=abs((m-u)[:,mid]).mean(),primary_worst_excess=check0('primary'),previous_worst_excess=check0('previous'),
                   primary_mid_harm=(abs((m-u)[:,mid])>abs((m-pred['primary'][:,g].sum(-1))[:,mid])+EPS).sum(),
                   previous_mid_harm=(abs((m-u)[:,mid])>abs((m-pred['previous'][:,g].sum(-1))[:,mid])+EPS).sum()))
    for i,(t,name) in enumerate(zip(tables,['各方案总分和条目','分数段误差变化','八项逐项误差','按人重抽区间','单独融合疲劳的变化','删除一人两人中间组','重复切分三四指标同优次数','改分受益人数与集中度','先按人平均再算指标的等预算检查']),525):save(t,f'表{i}_开发补充融合的'+name)
    print(pd.DataFrame(tables[0]).query('arm=="combined"').iloc[:,[0,1,5,6,7,9,10,12,13,14]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
