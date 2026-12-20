"""Development-only isolation of the incremental fatigue signal and single-run influence."""
from ensemble26 import *
from brief23 import r,row
def study2(d,z,arr):
    assert d.stage in ['original','extra']
    for f in d.folds:
        assert not np.intersect1d(f.te,f.tr).size
        np.testing.assert_array_equal(d.idx[f.row],f.te)
    def mix(x):return .5*(x+(x.sum(0,keepdims=True)-x)/(len(x)-1))
    s=arr['combined'].sum(-1)
    base=mix(z['previous'][:,:,3])
    b=d.full26
    def update(k):return mix(b[k][:,:,1]-b['no_resid'][:,:,1])
    def adjust(h,total=s):
        x=z['combined'].copy();x[:,:,3]=np.clip(h,0,3)
        return fixed(x,total)
    out={k:arr[k] for k in ['primary','previous','locked','combined','control_total','control','average']}
    out.update(separate=adjust(base+update('model')),none=adjust(base),
               opposite=adjust(base-update('model')),sham=adjust(base+update('sham')))
    out['spread']=fastproj(adjust(base+update('model'),arr['previous'].sum(-1)),s)
    for k,v in out.items():
        if k!='primary':checkscore(d,v.sum(-1))
        if k not in ('primary','previous','locked','control'):checkitems(v,s)
    return out
def met(y,a):
    t=y.sum(1);v=a.sum(-1);f=y[:,3];x=a[:,3];mid=(t>=10)&(t<=14)
    return dict(MAE=abs(t-v).mean(),RMSE=np.sqrt(np.mean((v-t)**2)),CCC=cc(t,v),item_ccc=np.mean([cc(y[:,j],a[:,j]) for j in range(8)]),
          F_ccc=cc(f,x),F_mae=abs(x-f).mean(),F_mse=np.mean((x-f)**2),middle=abs(t-v)[mid].mean())
def statistics(d,out):
    totals=[];loo=[];effects=[]
    for name,g in groups24(d):
        y=d.Y[g];t=y.sum(-1);n=len(y);ix=np.arange(n)[:,None];mid=(t>=10)&(t<=14)
        for run in [*range(d.reps),'pooled']:
            z={k:(v[:,g].mean(0) if run=='pooled' else v[run,g]) for k,v in out.items()}
            b=z['previous']
            base=dict(stage=d.stage,mode=name,run=run,n=n)
            # Each run is trained with predictions from all peer repeats, not independent training units.
            metrics={k:met(y,a) for k,a in z.items()}
            for k,a in z.items():
                change=abs(t-b.sum(1))-abs(t-a.sum(1))
                totals.append(dict(**base,arm=k,**metrics[k],helped=(change>EPS).sum(),harmed=(change< -EPS).sum(),
                       gross_share=change.max().clip(0)/np.maximum(change.clip(0).sum(),EPS),
                       mid_harm=(change[mid]< -EPS).sum(),mid_win=(change[mid]>EPS).sum(),
                       mid_harm_original=((abs(t-a.sum(1))-abs(t-z['primary'].sum(1)))[mid]>EPS).sum()))
                if k not in ('combined','separate','control_total','locked'):continue
                ma,c=deleted(t,a.sum(1)[None],b.sum(1)[None],ix)
                diffs=[deleted(y[:,j],a[:,j][None],b[:,j][None],ix)[1] for j in range(8)]
                ic=np.mean(diffs,axis=0);fc=diffs[3]
                g0=np.array([metrics[k][col]-metrics['previous'][col] for col in ['MAE','CCC','item_ccc','F_ccc']])*[-1.,1.,1.,1.]
                loo.append(dict(**base,arm=k,mae=g0[0],ccc=g0[1],item=g0[2],F=g0[3],three=np.all(g0[:3]>EPS),four=np.all(g0>EPS),
                       min_mae=ma.min(),min_ccc=c.min(),min_item=ic.min(),min_f=fc.min(),two_after=((ma>EPS)&(c>EPS)).sum(),
                       three_after=((ma>EPS)&(c>EPS)&(ic>EPS)).sum(),four_after=((ma>EPS)&(c>EPS)&(ic>EPS)&(fc>EPS)).sum()))
        rng=np.random.default_rng(267072)
        w=rng.multinomial(n,np.ones(n)/n,9999)/n
        f=y[:,3]
        for k in ['previous','control_total','combined','none','opposite','sham','spread']:
            def corr(x):
                v=w@x.T;ab=(w@f)[:,None]*v
                return (2*(w@(x*f).T-ab)/np.maximum(w@(x*x+f*f).T-2*ab,1.e-10)).mean(1)
            a=out['separate'][:,g,3];b=out[k][:,g,3]
            for policy in ['mean_metric','pooled']:
                if policy=='pooled':a=a.mean(0,keepdims=True);b=b.mean(0,keepdims=True)
                mae,c=deleted(f,a,b,ix)
                err=((b-f)**2-(a-f)**2).mean(0)
                for col,point,boot,removed in [('F_MAE',abs(b-f).mean()-abs(a-f).mean(),w@(abs(b-f)-abs(a-f)).mean(0),mae),
                        ('F_MSE',err.mean(),w@err,(err.sum()-err)/(n-1)),('F_CCC',(cc(f,a)-cc(f,b)).mean(),corr(a)-corr(b),c)]:
                    l,h=np.quantile(boot,[.025,.975])
                    effects.append(dict(stage=d.stage,mode=name,aggregation=policy,n=n,ref=k,score=col,gain=point,lo=l,hi=h,
                                   min_delete=removed.min(),loo_positive=sum(removed>EPS)))
    return totals,loo,effects
def run():
    result=[[] for i in range(3)]
    for tag in ('original','extra'):
        d,z=raw(tag);arr=study(d,z)
        with np.load(T/f'candidate_{tag}.npz') as h:
            for k,v in arr.items():np.testing.assert_allclose(h[k],v,atol=1.e-8,rtol=0)
        out=study2(d,z,arr)
        for dest,lst in zip(result,statistics(d,out)):dest.extend(lst)
    for i,(lst,name) in enumerate(zip(result,['分开融合疲劳增量的逐次及平均预测','按单次运行与平均预测的删人敏感性','疲劳增量单独融合与六类对照的配对区间']),534):
        save(lst,'表'+str(i)+'_开发复核'+name.replace('六类','七类'))
    print(pd.DataFrame(result[1]).query('stage=="extra" and mode=="all" and run=="pooled"').round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
