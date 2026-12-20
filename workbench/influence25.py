"""Post-lock sensitivity of total-score changes and matched attribution. No training or new selection."""
from evaluation25 import at,DEV,save,groups24,threadpool_limits,screen,np,pd,diagnostics25
EPS=1.e-8
def cc(a,p):
    xy=a.mean(-1)*p.mean(-1)
    return 2*((p*a).mean(-1)-xy)/((a*a+p*p).mean(-1)-2*xy)
def deleted(a,p,b,ix):
    n=a.size-ix.shape[1]
    def m(x):
        return (x.sum(-1,keepdims=True)-np.take(x,ix,axis=-1).sum(-1))/n
    def value(x):
        ab=m(x)*m(a)
        return 2*(m(a*x)-ab)/(m(a*a+x*x)-2*ab)
    return m(abs(a-b)-abs(a-p)).mean(0),(value(p)-value(b)).mean(0)
def measure(d,z,mode,g,k,ref):
    y=d.Y[g].sum(1);n=y.size
    p=z[k][:,g];b=z[ref][:,g]
    change=p-b;mu=y.mean();cb=cc(y,b)[:,None]
    x=(abs(y-b)-abs(y-p)).mean(0)
    c=((2*change*(y-mu)-cb*change*(b+p-2*mu))/((p*p+y*y).mean(1,keepdims=True)-2*p.mean(1,keepdims=True)*mu)).mean(0)
    np.testing.assert_allclose(c.mean(),(cc(y,p)-cc(y,b)).mean(),atol=1.e-10)
    meta=dict(stage=d.stage,mode=mode,arm=k,ref=ref,n=n,repeats=len(p))
    dist=[]
    for nm,vec in [('mae',x),('ccc',c)]:
        benefit=vec[vec>EPS];harm=-vec[vec< -EPS]
        dist.append(dict(**meta,metric=nm,gain=vec.mean(),benefited=len(benefit),harmed=len(harm),unchanged=n-len(harm)-len(benefit),
               positive=benefit.sum()/n,negative=-harm.sum()/n,strongest=vec.max()/n,weakest=vec.min()/n,
               mean_benefit=benefit.mean() if len(benefit) else 0,mean_harm=harm.mean() if len(harm) else 0,
               peak_positive=benefit.max()/benefit.sum() if len(benefit) else np.nan,peak_cost=harm.max()/harm.sum() if len(harm) else np.nan,
               abs_share=abs(vec).max()/max(abs(vec).sum(),EPS),active01=(abs(change).mean(0)>=.1-EPS).sum()))
    s=[]
    for drops in [1,2]:
        ix=np.arange(n)[:,None] if drops==1 else np.stack(np.triu_indices(n,1),axis=1)
        dm,dc=deleted(y,p,b,ix)
        idx=int(dm.argmin())
        for j in {0,idx,len(dm)-1}:
            rest=np.ones(n,bool);rest[ix[j]]=False
            np.testing.assert_allclose([dm[j],dc[j]],[x[rest].mean(),(cc(y[rest],p[:,rest])-cc(y[rest],b[:,rest])).mean()],atol=1e-10)
        s.append(dict(**meta,drop=drops,sets=len(dm),mae=x.mean(),ccc=c.mean(),mae_min=dm.min(),mae_max=dm.max(),
            ccc_min=dc.min(),ccc_max=dc.max(),ccc_at_minmae=dc[idx],mae_at_minccc=dm[dc.argmin()],
            mae_wins=sum(dm>EPS),ccc_wins=sum(dc>EPS),joint=sum((dm>EPS)&(dc>EPS)),both_worse=sum((dm< -EPS)&(dc< -EPS))))
    seg=[]
    for l,h in [(0,4),(5,9),(10,14),(15,24)]:
        t=(y>=l)&(y<=h)
        if not t.any():continue
        seg.append(dict(**meta,low=l,high=h,count=t.sum(),change01=sum(abs(change[:,t]).mean(0)>=.1-EPS),better=sum(x[t]>EPS),
               worse=sum(x[t]<-EPS),total_gain=x[t].sum()/n,ccc_contribution=c[t].sum()/n,mae_gain=x[t].mean(),
               ref_bias=(b[:,t]-y[t]).mean(),bias=(p[:,t]-y[t]).mean(),shift=change[:,t].mean()))
    return s,dist,seg
def fatigue(d,b):
    _,_,records=diagnostics25(d,b);out=[]
    t=pd.DataFrame(records)
    for (stage,feat,comp),r in t.groupby(['stage','feature','comparison']):
        if stage not in (d.stage+'_all_total',d.stage+'_all_sleep'):continue
        # Drop one matched pair or all dyads at one total. No re-matching.
        tag=stage.endswith('_sleep')
        sel=np.array([d.y[i,2]==d.y[j,2] for i,j in zip(r.i,r.j)])
        if tag:assert sel.all()
        for part,z in [('all',r),('concordant',r[sel]),('different',r[~sel])]:
            if len(z)<2 or (part!='all' and tag):continue
            u=z.gains_f.to_numpy()
            for unit in ('pair','score'):
                k=z.block.to_numpy() if unit=='score' else np.arange(len(u))
                _,iv=np.unique(k,return_inverse=True)
                if iv.max()<1:continue
                h=(u.sum()-np.bincount(iv,weights=u))/(len(u)-np.bincount(iv))
                out.append(dict(stage=stage,feature=feat,comparison=comp,partition=part,drop=unit,n=len(u),units=len(h),
                    gain=u.mean(),positive=sum(u>EPS),negative=sum(u< -EPS),unchanged=sum(abs(u)<=EPS),
                    loo_min=h.min(),loo_max=h.max(),kept_positive=sum(h>EPS),kept_negative=sum(h< -EPS)))
    return out
def main():
    tabs=[[],[],[],[]]
    for stage in ['official',*DEV]:
        d,b,a=at(stage)
        z={k:a[k].sum(-1) for k in ('primary','previous','combined')}
        if stage=='official':tabs[3]+=fatigue(d,b)
        check=screen(d,z)
        for mode,t in groups24(d):
            for k,ref in [('combined','primary'),('previous','primary'),('combined','previous')]:
                q=measure(d,z,mode,t,k,ref)
                if ref=='primary':
                    u=check[(check.arm==k)&(check['mode']==mode)].iloc[0]
                    np.testing.assert_allclose([u.loo_mae,u.loo_ccc],[q[0][0]['mae_min'],q[0][0]['ccc_min']],atol=1e-9)
                for v,w in zip(tabs,q):v.extend(w)
    for i,(name,rows) in enumerate(zip(['删一人及任意两人后总分双指标穷举','总分受益与受损的集中度','各分数组对总分误差及一致性变化的贡献','官方疲劳互换按配对和总分值删除复核'],tabs),453):
        save(rows,f'表{i}_{name}')
    print(pd.DataFrame(tabs[0]).head(4).round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):main()
