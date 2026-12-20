"""One locked retrospective total. See totals23_choice.md.
No candidate enumeration is performed for the official set."""
from confirm23 import *
import sys
CHOICE='sound__strict'
def kernel(v,f):
    _,p,g=features_for(v,f,['semantics','sound'])
    shift=ordinal(p+g['sound'],f,4.)
    aux=regression(g['semantics'],f,.7)
    point=consensus(f.u,shift,aux,2.)
    return p,shift,aux,point
def locked(v,f):
    p,proposal,aux,new=kernel(v,f)
    check(f.u,new)
    return dict(primary=f.u,proposed=new)
def dev(v,f):
    P,proposal,aux,new=kernel(v,f)
    base=ordinal(P,f,4.);n=len(f.u)
    return dict(primary=f.u,proposed=new,no_voice=consensus(f.u,base,aux,2.),no_check=proposal,
        constant=consensus(f.u,proposal,np.full(n,f.y.sum(1).mean()),2.),
        no_margin=consensus(f.u,proposal,aux,0.),score_only=ordinal(features_for(v,f,[])[0],f,4.),
        checked_signal=aux,unweighted=base)
def total_reg(d):
    level='full' if d.stage=='official' else 'dev';v=views(level)
    reg=stack_output(d,lambda f:locked(v,f) if d.stage=='official' else dev(v,f))
    with np.load(OUT/f'score_{d.stage}.npz') as q:
        np.testing.assert_allclose(reg['primary'],q['primary'],atol=1.e-7,rtol=0)
        reg['prior22']=q['paired_agree_reliable']
    if d.stage=='original':
        tab=pd.read_csv(next(O.glob('表331_*')))
        assert choices(tab).iloc[0].arm==CHOICE
        with np.load(C/'support_original.npz') as f:
            np.testing.assert_allclose(reg['proposed'],f[CHOICE],rtol=0,atol=1.e-8)
    x=reg.pop('checked_signal',None)
    if x is not None:np.savez_compressed(C/f'expert_{d.stage}.npz',signal=x)
    np.savez_compressed(C/f'totals_{d.stage}.npz',**reg)
    return reg
def intervals(d,reg,draws=9999):
    # Average CCC over replicates, resampling the same persons in every repeat.
    rng=np.random.default_rng(230161)
    y=d.Y.sum(1);p=reg['proposed'];b=reg['primary']
    w=rng.multinomial(d.n,np.ones(d.n)/d.n,size=draws)/d.n
    def cc(g):
        z=w@y
        a=z[:,None]*(w@g.T)
        return (2*(w@(g*y).T-a)/((w@(y*y))[:,None]+w@(g*g).T-2*a)).mean(1)
    pred_cc=cc(p)
    res=[];steps=[];bounds=[]
    for ref,u in reg.items():
        if ref=='proposed':continue
        gain=abs(y-u)-abs(y-p)
        dc=ccc(y,p)-ccc(y,u)
        for name,z,val,win in [('MAE',w@gain.mean(0),gain.mean(),(gain.mean(1)>1e-9).sum()),('CCC',pred_cc-cc(u),dc.mean(),(dc>1e-9).sum())]:
            lo,hi=np.nanquantile(z,[.025,.975])
            res.append(dict(stage=d.stage,ref=ref,metric=name,improvement=val,l95=lo,h95=hi,n=d.n,repeats=d.reps,positive_reps=win,draws=draws))
    for band,mask in [('all',y>=0),('0-9',y<10),('10-14',(y>=10)&(y<=14)),('15-24',y>=15),('automatic',d.pid[d.idx]>=600),('manual',d.pid[d.idx]<600)]:
        n=mask.sum()
        if n==0:continue
        base=abs(y[mask]-b[:,mask]);now=abs(y[mask]-p[:,mask]);g=base-now
        for j in range(d.reps):
            steps.append(dict(stage=d.stage,band=band,repeat=j+1,n=n,baseline=base[j].mean(),updated=now[j].mean(),gain=g[j].mean(),
                         better=sum(g[j]>1.e-8),worse=sum(g[j]<-1.e-8),tied=sum(abs(g[j])<=1.e-8),
                         moved=sum(abs(b[j,mask]-p[j,mask])>1e-8),worst_loss=max(0.,-g[j].min())))
        z=rng.choice(g.mean(0),(draws,n)).mean(1)
        lo,hi=np.quantile(z,[.025,.975])
        bounds.append(dict(stage=d.stage,band=band,n=n,repeats=d.reps,base=base.mean(),updated=now.mean(),gain=g.mean(),l95=lo,h95=hi,
              positive_repeats=sum(g.mean(1)>1.e-8),better=sum(g.mean(0)>1e-8),worse=sum(g.mean(0)<-1e-8),
              same=sum(abs(g.mean(0))<=1e-8),max_step=np.max(abs(b[:,mask]-p[:,mask])),min_gain=g.min()))
    return pd.DataFrame(res),pd.DataFrame(steps),pd.DataFrame(bounds)
def audit(tags,start):
    records=[]
    for tag in tags:
        d=dataset(tag)
        reg=total_reg(d);tab=score_report(d,reg)
        print(tab.query("arm in ['primary','prior22','proposed','no_voice','constant']")[['stage','arm','mae','ccc','rmse','middle','joint','moves','Auto_mae_gain','Auto_ccc_gain']].round(6).to_string(index=False),flush=True)
        data=intervals(d,reg)
        print(data[0].query("ref=='primary'").iloc[:,:8].round(6).to_string(index=False),flush=True)
        records.append([tab,*data])
    for j,name in enumerate(['固定总分候选与消融','固定总分对照的按人区间','各分数和访谈组逐次变化','分组整体变化与区间']):
        save(pd.concat([l[j] for l in records],ignore_index=True),f"表{start+j}_"+('官方回顾' if len(tags)==1 else '开发复核')+name)
if __name__=='__main__':
    with threadpool_limits(1):
        if sys.argv[1:]==['official']:audit(['official'],351)
        elif not sys.argv[1:]:audit(['original','extra','interview'],331+1)
        else:raise ValueError('choose development or locked official')

