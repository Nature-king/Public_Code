"""Participant-level paired effects, matched evidence swaps, and sensitivity to influential cases."""
from base24 import *
from swap23 import stage_pairs,summarize
def individual(d,b,draws=9999):
    rows=[];rng=np.random.default_rng(240052)
    for mode,m in groups24(d):
        n=m.sum();wt=rng.multinomial(n,np.ones(n)/n,draws)/n
        def err(k):return b[k][:,m]-d.Y[m][:,FOCUS]
        a=err('model')
        for k in b:
            if k=='model':continue
            h=err(k)
            for name,g in [('MSE',h*h-a*a),('MAE',abs(h)-abs(a))]:
                for j,slot in enumerate(['interest','fatigue','attention','three']):
                    x=g[:,:,j] if j<3 else g.mean(2)
                    mu=x.mean(0);lo,hi=ci(wt@mu);loo=(mu.sum()-mu)/(n-1)
                    rows.append(dict(stage=d.stage,mode=mode,n=n,ref=k,measure=name,target=slot,gain=mu.mean(),
                                     lower=lo,upper=hi,better=(mu>1.e-9).sum(),worse=(mu< -1.e-9).sum(),
                                     positive=(x.mean(1)>1.e-9).sum(),repeats=d.reps,
                                     loo_min=loo.min(),loo_max=loo.max()))
    return rows
def swaps(d,b):
    out=[]
    for f in d.folds:
        z={k:v[f.rep,f.row] for k,v in b.items()}
        out+=stage_pairs(d.stage,f.rep,f.num,f.te,d.y[f.te],f.s,d.pid[f.te]>=600,z,[
                ('model','template','full'),('prior','template','previous'),('model','no_resid','direct'),
                ('model','no_sleep','sleep'),('model','prior','added'),('model','no_ia','balance')])
    return out
def sum_swaps(rows):
    tab=summarize(rows);k=['stage','feature','comparison']
    details=[];rng=np.random.default_rng(240061)
    for key,z in pd.DataFrame(rows).groupby(k):
        h=z.gains_f.values
        u,iv=np.unique(z.block,return_inverse=True)
        counts=np.bincount(iv);sums=np.bincount(iv,weights=h)
        sel=rng.integers(len(u),size=(9999,len(u)))
        lo,hi=ci(sums[sel].sum(1)/counts[sel].sum(1))
        details.append(dict(**dict(zip(k,key)),F_lo=lo,F_hi=hi,F_active=sum(abs(h)>1.e-8),F_win=sum(h>1.e-8),
                        F_loss=sum(h< -1.e-8),F_repeats=sum(z.groupby('repeat').gains_f.mean()>1.e-9)))
    return tab.merge(pd.DataFrame(details),on=k)
def test():
    records=[];individuals=[]
    for stage in DEV:
        d=data(stage)
        with np.load(R/f'profile_{stage}.npz') as a:b=dict(a)
        records+=swaps(d,b);individuals+=individual(d,b)
    sw=sum_swaps(records);q=pd.DataFrame(individuals)
    save(sw,'表396_受访者同分同访谈模式的等幅证据互换')
    save(q,'表397_个人增益区间及去掉任一受访者的敏感性')
    print(sw.query("comparison=='equal_size' and feature in ['full','direct']").iloc[:,[0,1,5,6,13,-6,-5,-4]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):test()
