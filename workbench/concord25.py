"""Redetermine the remaining profile at the protected sum.
Separate a training-only severity curve from residual contrast calibration."""
from base25 import *
from scipy.special import softmax
def assign(f,base,total,rule=None):
    y=f.y;t=y.sum(1);p=fastproj(base,total)
    mu=y.mean(0);s=total
    templ=scorecenters(s,mu)
    hint=p-templ
    def kernel(a):
        w=softmax(-.5*((s[:,None]-t)/a)**2,axis=1)
        return fastproj(w@y,s)
    def slope(t,y):
        q=t-t.mean()
        return (q@y)/(q@q)
    trend=slope(t,y);m=mu+np.outer(s-t.mean(),trend)
    c=ccc(y.T,f.cv.T)
    q=f.cv-f.cv.mean(0)
    kt=slope(f.pred,f.cv)
    # OOF regression estimates the spread of the earlier model; use relative scale
    # to avoid expanding or shrinking every item in the same direction.
    sigma=y.std(0)/f.cv.std(0).clip(.1)
    native=y.std(0)/y.std(0).mean();adj=sigma/sigma.mean()
    dx=(s[:,None]-t.mean())
    delta=dx*(trend-1./8)
    # Reject implausible extra movements at extreme totals with bounded projection.
    variants={'raw':p,'linear':p+delta,'scaled':mu+(p-mu)*sigma,
         'relative':mu+(p-mu)*adj,'dispersion':p+dx*(native-1)/8,
         'variance':p+dx*(native**2/np.mean(native**2)-1)/8,
         'curve':p+kernel(3.)-templ,'consensus':p+.5*(delta+kernel(3.)-templ),
         'oof':p+dx*(trend-kt),'norm':p+hint*(sigma-1),
         'agreement':p+dx*(native-1)/8+hint*(sigma-1),
         'gradient':p+dx*((trend-c*kt)/c.clip(.25)),
         'gradient_center':p+dx*((trend-c*kt)/c.clip(.25)-((trend-c*kt)/c.clip(.25)).mean())}
    if rule=='raw':return p
    out={'raw':p}
    for k,z in variants.items():
        if k in ('raw','gradient_center'):continue
        for policy in ['fixedF','all']:
            for r in [.5,1.]:
                name=k+'_'+policy+('_half' if r<1 else '')
                if rule and name!=rule:continue
                v=p+r*(z-p)
                if policy=='all':ans=fastproj(v,total)
                else:
                    ix=[j for j in range(8) if j!=3]
                    ans=p.copy();ans[:,ix]=fastproj(v[:,ix],s-p[:,3])
                if rule:return ans
                out[name]=ans
    if rule:raise ValueError(rule)
    return out
def evaluate(d,z):
    rows=[]
    for k,b in z.items():
        assert b.min()>=-1.e-8 and b.max()<=3+1.e-8
        np.testing.assert_allclose(b.sum(2),z['raw'].sum(2),atol=1.e-8,rtol=0)
        for mode,g in groups24(d):
            p=b[:,g];q=z['raw'][:,g];y=d.Y[g]
            def metric(a):return np.stack([ccc(y[:,j],a[:,:,j]) for j in range(8)],axis=1)
            cc=metric(p);im=cc-metric(q)
            rows.append(dict(stage=d.stage,mode=mode,arm=k,ccc=cc.mean(),mse=((p-y)**2).mean(),mae=abs(p-y).mean(),
                 gain=im.mean(),mse_gain=((q-y)**2-(p-y)**2).mean(),mae_gain=(abs(q-y)-abs(p-y)).mean(),
                 lift=(im.mean(1)>1e-8).sum(),items_better=(im.mean(0)>1.e-8).sum(),
                 fatigue_ccc=im[:,:,][...,3].mean(),fatigue_mse=((q-y)**2-(p-y)**2)[:,:,3].mean()))
    return pd.DataFrame(rows)
def predictions(tag,rule=None):
    d=dev(tag)
    with np.load(S/f'profile_{tag}.npz') as b:tri=b['model']
    with np.load(S/f'total_{tag}.npz') as b:u=b['model']
    def one(f):
        p=f.ref.copy();p[:,FOCUS]=tri[f.rep,f.row]
        tab=assign(f,p,u[f.rep,f.row],rule)
        return {'selected':tab,'raw':fastproj(p,u[f.rep,f.row])} if rule else tab
    return d,stack_output(d,one)
def screen25():
    frames=[]
    for tag in ('original','interview'):
        d,z=predictions(tag)
        frames.append(evaluate(d,z))
        np.savez_compressed(S/f'concord_{tag}.npz',**z)
    a=pd.concat(frames);save(a,'表442_保持新总分时的条目一致性与误差折中')
    g=a.groupby('arm')[['gain','mse_gain','mae_gain','fatigue_ccc','fatigue_mse']].min()
    print(g.sort_values('gain',ascending=False).head(5).round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):screen25()
