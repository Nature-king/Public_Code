"""Coherent item allocation. Block the total direction before the first projection."""
from base26 import *
def distribute(x,t,weights=None):
    if weights is None:return fastproj(x,t)
    w=np.broadcast_to(weights,x.shape).clip(.05)
    low=np.min(-x/w,axis=-1);high=np.max((3-x)/w,axis=-1)
    for _ in range(43):
        mid=.5*(low+high)
        below=(np.clip(x+w*mid[...,None],0.,3.).sum(-1)<t)
        low=np.where(below,mid,low);high=np.where(below,high,mid)
    return np.clip(x+w*((low+high)*.5)[...,None],0.,3.)
def fixed(x,t,keep=(3,),weights=None):
    fixed=list(keep);free=[j for j in range(x.shape[-1]) if j not in fixed]
    s=x[...,fixed].sum(-1)
    need=np.clip(s,np.maximum(0,t-3.*len(free)),np.minimum(t,3.*len(fixed)))
    out=x.copy()
    out[...,fixed]=fastproj(x[...,fixed],need)
    out[...,free]=distribute(x[...,free],t-need,None if weights is None else np.asarray(weights)[...,free])
    checkitems(out,t)
    return out
def arms(f,source,t):
    e=f.cv-f.y
    resid=e-e.mean(0)
    diag=resid.var(0);diag/=diag.mean()
    row=resid.T@resid.sum(1);row=row/row.mean()
    cov=.5*(diag+row)
    v=source
    out={'before':v,'all':fastproj(v,t),'first':fixed(v,t),'three':fixed(v,t,SUB),
        'variance':fixed(v,t,weights=diag),'covariance':fixed(v,t,weights=cov)}
    return out
def compare(d,a,t):
    out=[]
    for mode,m in groups24(d):
        y=d.Y[m];ref=a['before'][:,m];base=a['all'][:,m];yF=y[:,3]
        for k,x in a.items():
            p=x[:,m];z=p[:,:,3];r=ref[:,:,3];c=base[:,:,3]
            shift=z-r
            cost=(c-yF)**2-(z-yF)**2
            err=(base-y)**2-(p-y)**2
            gap=(t[:,m]-ref.sum(2))
            out.append(dict(stage=d.stage,mode=mode,arm=k,n=m.sum(),reps=d.reps,total_moved=(abs(gap)>EPS).sum(),F_moved=(abs(shift)>EPS).sum(),
              F_abs_shift=abs(shift).mean(),F_ccc=ccc(yF,z).mean(),F_mae=abs(yF-z).mean(),F_mse=((yF-z)**2).mean(),
              I_ccc=macro_ccc(y,p),I_mae=abs(y-p).mean(),I_mse=((y-p)**2).mean(),F_mse_saved=cost.mean(),F_better=(cost>EPS).sum(),
              F_worse=(cost< -EPS).sum(),other7_mse_saved=err[:,:,OTH].mean(),item_ccc_gain=macro_ccc(y,p)-macro_ccc(y,base),
              alignment=(2*shift*(r-yF)).mean(),penalty=(shift**2).mean()))
            np.testing.assert_allclose(((z-yF)**2-(r-yF)**2).mean(),out[-1]['alignment']+out[-1]['penalty'],atol=1e-10)
    return out
def run():
    rows=[]
    for tag in DEV:
        d=data26(tag)
        for p in ['r24','r25','later']:
            def one(f):
                z=f.a24['model'] if p=='r24' else f.a25['model']
                t={'r24':f.v24,'r25':f.wide,'later':f.z25}[p]
                return arms(f,eight(f,z),t)
            b=stack_output(d,one)
            t=dict(r24=d.score24,r25=d.wide,later=d.z25)[p]
            rows.extend(dict(policy=p,**a) for a in compare(d,b,t))
    save(rows,'表482_总分修正先后顺序与疲劳及其余七项误差分解')
    t=pd.DataFrame(rows);print(floats(t.query('stage=="extra" and mode=="auto" and policy=="later"')[['arm','F_moved','F_ccc','I_ccc','I_mae','F_mse_saved','other7_mse_saved']]))
if __name__=='__main__':
    with threadpool_limits(1):run()
