"""Round 25, use frozen outputs and the inner-training versions from round 24."""
from score24 import *
from confirm23 import loo
from interval23 import reflected
from pathlib import Path
from scipy.special import expit
from itertools import combinations
S=W/'review25_local';S.mkdir(exist_ok=True)
@lru_cache(None)
def dev(tag):
    d=data(tag)
    with np.load(R/f'profile_{tag}.npz') as b:d.old24=b['model']
    with np.load(R/f'total_{tag}.npz') as z:d.score24=z['model']
    for f in d.folds:
        f.v24=d.score24[f.rep,f.row]
        f.p24=d.old24[f.rep,f.row]
    return d
def decision(f):
    u=f.u;y=f.y.sum(1);s=np.sign(np.clip(u,10.,14.)-u)
    return NS(u=u,y=y,mu=y.mean(),sd=y.std(),c=float(ccc(y,f.pred)),s=s,rad=abs(reflected(u)-u))
def reference(f,v):
    models,support,last=evidence(v,f,'item')
    p=models['item'];a=decision(f);u=f.u
    old=risks(f,models,support,'item_single_adaptive')['item_single_adaptive']
    if hasattr(f,'v24'):np.testing.assert_allclose(old,f.v24,rtol=0,atol=1.e-8)
    return a,p,support,old
def diagnosis(f,v):
    a,p,z,old=reference(f,v)
    t=a.s*(z-a.u);g=(a.rad>0)
    m=a.s*((p>.5).sum(1)-a.u)
    c=a.s*(p.sum(1)-a.mu-a.c*(a.u-a.mu))
    return dict(eligible=g,med=m>0,cc=c>0,joint=(m>0)&(c>0),agree=(t>0),margin=t>2,
        move=abs(old-a.u)>1e-7,large=abs(old-a.u)>.1)
def screen(d,reg):
    y=d.Y.sum(1);u=reg['primary'];rows=[]
    for k,z in reg.items():
        guard(u,z)
    for mode,g in groups24(d):
        a=y[g];n=len(a);p=u[:,g];cp=ccc(a,p)
        b=loo(y,u,g);mid=(a>=10)&(a<=14)
        for arm,z in reg.items():
            h=z[:,g]
            v=abs(a-p)-abs(a-h);gain=v.mean(0)
            cc=ccc(a,h)-cp;loss=loo(y,z,g)-b
            drop=(gain.sum()-gain)/(n-1.)
            direction=v.mean(1)
            m=abs(p-h).mean(0);v0=abs(gain).sum()
            rows.append(dict(stage=d.stage,mode=mode,arm=arm,n=n,repeats=len(u),
                mae=abs(a-h).mean(),rmse=np.sqrt(((a-h)**2).mean(1)).mean(),ccc=ccc(a,h).mean(),
                mae_gain=gain.mean(),ccc_gain=cc.mean(),loo_mae=drop.min(),loo_ccc=loss.min(),
                joint=np.sum((cc>1e-8)&(direction>1e-8)),loo_both=sum((drop>1e-8)&(loss>1e-8)),
                better=(gain>1e-7).sum(),worse=(gain< -1e-7).sum(),moves=(m>1e-7).sum(),moves01=(m>=.1).sum(),
                effective=v0**2/max(gain@gain,1e-12),concentration=max(abs(gain))/max(1.e-12,v0),
                middle=abs(a[mid]-h[:,mid]).mean(),middle_loss=(v[:,mid]<-1e-7).sum(),middle_gain=v[:,mid].mean(),
                low_gain=v[:,a<10].mean(),high_gain=v[:,a>=15].mean(),step=m.mean()))
    return pd.DataFrame(rows)
def study():
    v=views('dev');rows=[]
    for tag in ('original','interview'):
        d=dev(tag)
        bank=stack_output(d,lambda f:diagnosis(f,v))
        for mode,g in groups24(d):
            rows.append(dict(stage=tag,mode=mode,n=g.sum(),**{k:m[:,g].sum(1).mean() for k,m in bank.items()}))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    save(rows,'表425_上轮总分连续筛选各条件下的开发覆盖人数')
if __name__=='__main__':
    with threadpool_limits(1):study()
