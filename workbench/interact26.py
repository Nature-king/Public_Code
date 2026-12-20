"""Block interference before changing the total. Test fixed, direction-gated and conditional updates."""
from combined26 import *
from score26 import kernels
def evidence(f,level):
    y=f.y;t=y.sum(1);p=f.pred
    x=f.cv;e=y-x;n=len(y)
    # Fold-local kernel residual estimate. Also include a predictor of item error conditional on total error.
    g=kernels(f,level)
    a=np.vstack((x,f.q))
    a=(a-x.mean(0))/x.std(0).clip(.1)/np.sqrt(8.)
    k=a@a[:n].T
    v=t-p
    C=e-e.mean(0);s=C.T@(v-v.mean())/np.sum((v-v.mean())**2)
    lab=np.column_stack([e,C-np.outer(v-v.mean(),s)])
    H=k+g['joint']*3.
    m=fit_kernel(H,lab-lab.mean(0),8.)+lab.mean(0)
    lin=fit_kernel(k,lab-lab.mean(0),8.)+lab.mean(0)
    aux=fit_kernel(g['joint'],lab-lab.mean(0),6.)
    return dict(rest=m[:,8:],error=m[:,:8],contrast=aux[:,8:],simple=lin[:,8:],full=aux[:,:8])
def hints(tag):
    p=T/f'adjust_{tag}.npz'
    if p.exists():
        with np.load(p) as h:return dict(h)
    d=bind(tag)
    reg=stack_output(d,lambda f:evidence(f,'dev'))
    np.savez_compressed(p,**reg)
    return reg
def align(f,h,profiles=None,total=None):
    t=f.u26 if total is None else total
    b=f.b if profiles is None else profiles
    v=eight(f,b['model'])
    u=f.u
    # Variance weighting with 50% shrinkage toward the mean, then a constrained reallocation.
    err=f.cv-f.y
    diag=err.var(0);diag=diag/diag.mean()
    w=(diag+1.)*.5
    raw=fastproj(v,t);step=raw[:,3]-v[:,3]
    z0=fixed(v,t)
    base=fixed(v,t,weights=w)
    def adjust(weight,target=None):
        p=raw.copy() if target is None else target.copy()
        p[:,3]=v[:,3]+weight*step
        return fixed(p,t,weights=w)
    gain=b['model'][:,1]-f.m[:,1]
    active=b['model'][:,1]-b['no_sleep'][:,1]
    delta=b['model'][:,1]-b['no_resid'][:,1]
    guess=h['error'][:,3]+f.q[:,3]-v[:,3]
    rd=h['rest'][:,3]
    out=dict(ordinary=raw,protected=z0,variance=base,half=adjust(.5),
             same_direction=adjust(step*gain>0),
             activity=adjust(step*delta>0),sleep=adjust(step*active>0),
             corroborate=adjust((step*gain>0)&(step*delta>0)),
             signed=adjust(np.where(step*gain>=0,1.,.25)),
             supported=adjust((step*gain>0)|(step*delta>0)),
             shrink=adjust(np.minimum(abs(gain)/np.maximum(abs(step),1e-8),1)),
             signed_limit=adjust(np.where(step*gain>0,np.minimum(abs(gain)/np.maximum(abs(step),1e-8),1.),0.)),
             model=adjust(guess*step>.5*step*step),
             orthogonal=adjust(rd*step>0),
             blend=adjust(.5*((gain*step>0).astype(float)+(step*guess>0))),
             majority=adjust(((step*gain>0).astype(int)+(step*guess>0)+(step*delta>0))>=2))
    out['damped']=adjust(np.where((step*delta<0)&(step*gain<0),.25,1.))
    return out
def compare26(d,z,ref):
    out=[]
    for mode,m in groups24(d):
        y=d.Y[m];a=ref[:,m]
        def scores(v):
            return np.column_stack([ccc(y[:,i],v[:,:,i]) for i in range(8)])
        c=scores(a)
        for k,x in z.items():
            p=x[:,m];checkitems(p,d.total26[:,m])
            g=scores(p);dy=(a-y)**2-(p-y)**2
            f0=d.full26['model'][:,m,1]
            out.append(dict(stage=d.stage,mode=mode,n=m.sum(),reps=d.reps,arm=k,item_ccc=g.mean(),item_mse=((p-y)**2).mean(),item_mae=abs(p-y).mean(),
                  F_ccc=g[:,3].mean(),F_mse=((p[:,:,3]-y[:,3])**2).mean(),F_mae=abs(p[:,:,3]-y[:,3]).mean(),
                  F_change=(abs(p[:,:,3]-f0)>EPS).sum(),F_step=abs(p[:,:,3]-f0).mean(),F_gain=(g[:,3]-c[:,3]).mean(),F_saved=dy[:,:,3].mean(),
                  others_gain=(g[:,OTH]-c[:,OTH]).mean(),others_saved=dy[:,:,OTH].mean(),item_gain=(g-c).mean(),mse_gain=dy.mean(),
                  mae_gain=(abs(a-y)-abs(p-y)).mean(),ccc_wins=(g.mean(1)>c.mean(1)+EPS).sum()))
    return pd.DataFrame(out)
def prod(d,h):
    return stack_output(d,lambda f:align(f,{k:v[f.rep,f.row] for k,v in h.items()}))
def study():
    out=[]
    for tag in ['original','interview']:
        d=bind(tag)
        z=prod(d,hints(tag));out.append(compare26(d,z,z['ordinary']))
        np.savez_compressed(T/f'align_{tag}.npz',**z)
    tab=pd.concat(out);save(tab,'表495_先保留疲劳再协调总分与方向冲突的开发比较')
    print(tab.query("mode!='manual'").groupby('arm')[['F_gain','F_saved','others_saved','item_gain','mae_gain']].min().sort_values('F_gain',ascending=False).head(5).round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):study()
