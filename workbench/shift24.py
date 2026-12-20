"""Why can aggregated improvement fail the equal-size exchange?
Account for location, discrimination and step size; never fit a new official endpoint.
"""
from test24 import *
def audit_shift(d,b,arms):
    out=[]
    for mode,m in groups24(d):
        h=d.Y[m];n=len(h)
        # H acts on people, within exact observed total. Labels enter diagnostics only.
        H=contrast_matrix(h,'matched');y=h[:,3];sl=h[:,2]
        n_eff=round(np.trace(H))
        truth=h[:,3];tp=d.template[:,m,1]
        pred=arms['primary'][:,m,2]
        for name,k,ref in [('overall','model','template'),('previous','prior','template'),
                     ('sleep','model','no_sleep'),('day','model','no_resid'),('balance','model','no_ia')]:
            a=b[k][:,m,1];g=b[ref][:,m,1]
            delta=a-g;e=y-g
            def dot(x,y):return (x*y).mean()
            def within(x):return x@H
            gain=e*e-(e-delta)**2
            between=2*dot(delta-within(delta),e-within(e))
            inside=2*dot(within(delta),within(e));size=dot(delta,delta)
            np.testing.assert_allclose(gain.mean(),between+inside-size,atol=1.e-10)
            mean=2*np.mean(e.mean(1)*delta.mean(1))
            centered=2*dot(delta-delta.mean(1,keepdims=True),e-e.mean(1,keepdims=True))
            np.testing.assert_allclose(gain.mean(),mean+centered-size,atol=1.e-10)
            out.append(dict(stage=d.stage,mode=mode,n=n,channel=name,matched_df=n_eff,repeats=d.reps,ref=ref,
               actual_sleep_fatigue=corr(sl,y),within_sleep_fatigue=corr(H@sl,H@y),
               sleep_pred_corr=corr(pred.mean(0),sl),sleep_pred_within=corr(H@pred.mean(0),H@sl),
               fatigue_delta_corr=corr(delta,e),delta_true_sleep=corr(H@delta.mean(0),H@sl),
               corr_within=corr(within(delta),within(e)),gain=gain.mean(),mae_gain=(abs(e)-abs(e-delta)).mean(),
               location=mean,personal=centered,between=between,within=inside,cost=size,
               delta_mean=delta.mean(),target_mean=e.mean(),delta_sd=delta.std()))
    return out
def influence(d,arms):
    out=[]
    y=d.Y.sum(1)
    for mode,m in groups24(d):
        u=d.total[:,m];t=y[m]
        for k in ('combined','previous'):
            z=arms[k][:,m].sum(2);n=len(t)
            e=abs(t-u)-abs(t-z);dd=e.mean(0)
            from confirm23 import loo
            ma=(dd.sum()-dd)/(n-1);cc=loo(y,arms[k].sum(2),m)-loo(y,d.total,m)
            cp=(abs(z-u)>1.e-7).any(0)
            out.append(dict(stage=d.stage,mode=mode,n=n,arm=k,responsive=cp.sum(),repeats=len(u),
                   mae_gain=dd.mean(),ccc_gain=(ccc(t,z)-ccc(t,u)).mean(),loo_mae_min=ma.min(),loo_mae_max=ma.max(),
                   loo_ccc_min=cc.min(),loo_ccc_max=cc.max(),loo_joint=sum((cc>1.e-7)&(ma>1.e-7)),
                   improved=(dd>1.e-7).sum(),worse=(dd< -1.e-7).sum(),absolute_contributions=abs(dd).sum(),
                   eff_cases=dd.dot(dd) and abs(dd).sum()**2/dd.dot(dd)))
    return out
def run():
    z=[];a=[]
    for tag in [*DEV,'official']:
        d,b,m=full_results(tag)
        z+=audit_shift(d,b,m);a+=influence(d,m)
    tab=pd.DataFrame(z)
    save(tab,'表410_疲劳增益中的同分方向组间偏差与修正代价')
    save(a,'表411_双提升依赖的人数与删人复查')
    print(tab.query("channel=='sleep' and (mode=='auto' or stage in ['interview','official'])")[['stage','within_sleep_fatigue','sleep_pred_within','corr_within','delta_true_sleep','gain','between','within','cost']].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
