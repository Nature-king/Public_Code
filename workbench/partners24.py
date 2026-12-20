"""Use every eligible donor to check sensitivity to the arbitrary partner choice.
Weights sum to one per recipient, then average across covered recipients. Diagnosis only.
"""
from test24 import *
from comparisons import match_projected
def donors(d,b):
    assert d.reps==1
    y=d.Y;z=y[:,FOCUS];t=y.sum(1);sl=y[:,2]
    s=np.full(d.n,np.nan)
    for f in d.folds:s[f.row]=f.s
    assert np.isfinite(s).all()
    out=[]
    for condition,m in [('same_total',t[:,None]==t),('total_and_sleep',(t[:,None]==t)&(sl[:,None]==sl))]:
        for cap in (3,24):
            ok=m&(~np.eye(len(y),dtype=bool))&(abs(s[:,None]-s)<=cap)
            i,j=np.where(ok);n=(ok.sum(1)>0).sum()
            if not n:continue
            wt=1./ok.sum(1)[i]/n
            assert np.isclose(wt.sum(),1.)
            for ref in ('template','no_sleep','no_resid','prior'):
                base=b[ref][0];a=b['model'][0];v=base[i];delta=a-base
                donor=fastproj(v+delta[j],v.sum(1))
                p,q,r=match_projected(v,a[i],donor)
                for how,l,h in [('equal_size',p,q),('original',a[i],donor)]:
                    val=((h-z[i])**2-(l-z[i])**2)
                    gain=wt@val
                    mae=wt@(abs(h-z[i])-abs(l-z[i]))
                    out.append(dict(stage=d.stage,condition=condition,caliper=cap,ref=ref,comparison=how,
                         recipients=n,eligible_pairs=len(i)//2,subjects=d.n,informative_dyads=int(np.sum(abs(val[:,1])>1e-9)),
                         directed=len(i),three=gain.mean(),F=gain[1],I=gain[0],A=gain[2],F_mae=mae[1]))
    return out
def run():
    rows=[]
    for tag in ('interview','official'):
        d,b,_=full_results(tag)
        rows.extend(donors(d,b))
    tab=pd.DataFrame(rows)
    save(tab,'表421_自动访谈同分和同睡眠所有可交换对象的逐人复核')
    print(tab.query("caliper==3 and ref in ['template','no_resid'] and comparison=='equal_size'").iloc[:,[0,1,3,5,6,11,14]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
