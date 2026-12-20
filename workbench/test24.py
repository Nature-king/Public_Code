"""Read only predictions fixed before the retrospective test. No official selection."""
from freeze24 import verify
from evidence24 import *
def full_results(tag):
    if tag=='official':
        verify()
        with np.load(R/'prediction.npz') as z:
            p=z['profile'][None];v=z['total'][None];score=z['score_only'][None];full=z['model'][None]
            b={j[3:]:z[j][None] for j in z.files if j.startswith('ab_')}
        d=dataset('official')
        with np.load(C/'official23_prediction.npz') as z:
            d.p=z['new_fixed_profile'][None];d.v23=z['new'][None];d.orig=z['old'][None];last=z['combined'][None]
        assert d.n==56
        d.auto=d.pid[d.idx]>=600
        assert d.auto.all()
        d.prior=b['prior']
        np.testing.assert_allclose(d.prior,d.p[:,:,FOCUS],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(d.template,b['template'],atol=1.e-9,rtol=0)
    else:
        d=data(tag)
        with np.load(R/f'profile_{tag}.npz') as z:b=dict(z)
        with np.load(R/f'total_{tag}.npz') as z:v=z['model']
        p=d.p.copy();p[:,:,FOCUS]=b['model']
        score=fastproj(d.orig,v);full=fastproj(p,v);last=fastproj(d.p,d.v23)
    np.testing.assert_allclose(p[:,:,FOCUS],b['model'],atol=1e-9)
    guard(d.total,v)
    arms={'primary':d.orig,'previous_profile':d.p,'previous':last,'profile':p,'total_only':score,'combined':full}
    for k,item in arms.items():
        s=d.total if k in ('primary','profile','previous_profile') else d.v23 if k=='previous' else v
        np.testing.assert_allclose(item.sum(2),s,atol=1.e-7,rtol=0)
        assert item.min()>=-1.e-8 and item.max()<=3+1.e-8
    return d,b,arms
def endpoints(d,arms):
    rows=[];bands=[];items=[];draws=[];rng=np.random.default_rng(240877)
    for mode,m in groups24(d):
        truth=d.Y[m];y=truth.sum(1);u=d.total[:,m];n=len(y)
        mid=(y>=10)&(y<=14)
        base=arms['primary'][:,m];prev=arms['previous'][:,m]
        for k,allp in arms.items():
            p=allp[:,m];z=p.sum(2);gain=abs(y-u)-abs(y-z)
            cc=ccc(y,z);im=cc-ccc(y,u)
            rows.append(dict(stage=d.stage,mode=mode,n=n,repeats=len(z),arm=k,MAE=abs(y-z).mean(),RMSE=np.sqrt(((y-z)**2).mean(1)).mean(),CCC=cc.mean(),
                middle_n=mid.sum(),middle_MAE=abs(y[mid]-z[:,mid]).mean(),middle_worse=(gain[:,mid]<-1.e-7).sum(),
                middle_better=(gain[:,mid]>1.e-7).sum(),item_ccc=macro_ccc(truth,p),item_mae=abs(truth-p).mean(),item_mse=((truth-p)**2).mean(),
                mae_gain=gain.mean(),ccc_gain=im.mean(),joint=((gain.mean(1)>1e-8)&(im>1e-8)).sum(),
                better=(gain>1.e-7).sum(),worse=(gain< -1.e-7).sum(),same=(abs(gain)<=1.e-7).sum(),moved=(abs(u-z)>1.e-7).sum()))
            for j in range(8):
                a=truth[:,j];b=p[:,:,j]
                items.append(dict(stage=d.stage,mode=mode,arm=k,item=j+1,ccc=ccc(a,b).mean(),mae=abs(a-b).mean(),mse=((a-b)**2).mean(),
                     vs_primary=((a-base[:,:,j])**2-(a-b)**2).mean(),vs_last=((a-prev[:,:,j])**2-(a-b)**2).mean()))
            for l,h in [(0,4),(5,9),(10,14),(15,24)]:
                ix=(y>=l)&(y<=h)
                if ix.any():
                    g=gain[:,ix];b=z[:,ix]-y[ix]
                    bands.append(dict(stage=d.stage,mode=mode,arm=k,low=l,high=h,n=ix.sum(),reps=len(z),
                         MAE=abs(b).mean(),RMSE=np.sqrt(np.mean(b*b,axis=1)).mean(),bias=b.mean(),
                         gain=g.mean(),better=(g>1.e-7).sum(),worse=(g< -1.e-7).sum(),same=(abs(g)<=1e-7).sum()))
        w=rng.multinomial(n,np.ones(n)/n,9999)/n
        def cboot(a,b):
            av=(w@a)[:,None];ab=av*(w@b.T)
            return (2*(w@(a*b).T-ab)/np.maximum((w@(a*a))[:,None]+w@(b*b).T-2*ab,1.e-9)).mean(1)
        def contrast(a):
            z=a.sum(2)
            return dict(mae=-(w@abs(z-y).mean(0)),ccc=cboot(y,z),rmse=-np.sqrt(w@((y-z)**2).T).mean(1),
                 item_ccc=np.mean([cboot(truth[:,j],a[:,:,j]) for j in range(8)],0),
                 item_mse=-(w@((a-truth)**2).mean((0,2))))
        vals={k:contrast(x[:,m]) for k,x in arms.items() if k in ['combined','primary','previous','profile']}
        for comp,ref in [('combined','primary'),('combined','previous'),('profile','primary')]:
            for metric,z in vals[comp].items():
                v=z-vals[ref][metric];lo,hi=ci(v)
                draws.append(dict(stage=d.stage,mode=mode,n=n,arm=comp,ref=ref,metric=metric,low=lo,high=hi,draws=len(v),positive=(v>1e-8).mean()))
    return rows,bands,items,draws
def run():
    allrows=[[],[],[],[]]
    for tag in ['official',*DEV]:
        d,b,z=full_results(tag)
        if tag=='official':
            save(metrics24(d,b),'表403_官方56人锁定后的疲劳分配与消融')
            save(individual(d,b),'表404_官方56人同小计三项的被试配对区间')
            save(sum_swaps(swaps(d,b)),'表405_官方56人等幅互换的归属检验')
        for a,r in zip(allrows,endpoints(d,z)):a.extend(r)
    for j,(z,name) in enumerate(zip(allrows,['原定稿上轮及本轮的统一总分和八项评价','分数段内逐人绝对误差与偏差','逐条目八项模型对照','总分与八项的配对重采样区间'])):
        save(z,'表'+str(406+j)+'_'+name)
    print(pd.DataFrame(allrows[0]).head(6).round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
