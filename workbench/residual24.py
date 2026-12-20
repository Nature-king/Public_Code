"""Development-only. Fit item-specific deviations conditional on total and predicted sleep.
Split changes orthogonally along F vs (I,A) and I vs A to isolate who benefits.
"""
from axes24 import *
from guard23 import FAMILIES
from contrast23 import prepare
def blocks24(v):
    k=('facet','stance','react','nli22','earlysign','prosody','pacing','content','polar','evidence','embsign','context')
    # Each profile block targets F, with I / concentration as within-interview controls
    extra={'F_'+j:v[j][:,1]-.5*(v[j][:,0]+v[j][:,2]) for j in k}
    extra.update({'all_'+j:v[j].reshape(len(v[j]),-1) for j in k})
    extra.update({j:v[j] for j in ['low','L4center','L12long','tone','mood','disc','affect','selftext','overview','quality']})
    return extra
def channel(f,w,v,t=None,ref=None,kind='conditional',pen=16.):
    if t is None:t=v
    a=v[f.tr];b=t[f.te];center=a if ref is None else t[ref]
    sd=a.std(0).clip(1e-6)
    x=np.clip((a-a.mean(0))/sd,-4.,4.);z=np.clip((b-center.mean(0))/sd,-4.,4.)
    if x.shape[1]>40:x,z=residual(x,nuisance(f.tr,f.y,'basic'),z)
    if kind=='conditional':
        Q=w.H-np.outer(w.h,w.h)/max(1e-9,w.h@w.h)
        x,z=projfit(x,z,f.pred,f.u)
        coef=slope(w.h,w.H@x)
        z-=w.s[:,None]*coef
    else:Q=w.H
    a=Q@x;y=Q@w.Y
    k=a@a.T
    reg=max(1.e-6,pen*np.sum(x*x)/len(x))
    return z@(a.T@solve(k+reg*np.eye(len(x)),y,assume_a='pos'))
def x_axis(z,axis):
    if axis=='both':return z
    v=np.array([-.5,1.,-.5]) if axis=='f' else np.array([1.,0.,-1.])
    return np.outer(z@v/(v@v),v)
def step(w):
    return x_axis(w.sy,'f')
def predict_resid(f,v,x):
    w=basis(f);p=acoustic(f,v);s=step(w)
    prior=p+.5*s
    d=dict(anchor=prior,zero=p)
    for name,z in x.items():
        full=channel(f,w,z)
        for a in ['both','f','ia']:
            d[name+'_'+a]=prior+x_axis(full,a)
    return {k:fastproj(y,f.m.sum(1)) for k,y in d.items()}
def inspect_resids():
    v=pool_features('dev');x=blocks24(v)
    tabs=[]
    for stage in ('original','interview'):
        d=data(stage)
        bank=stack_output(d,lambda f:predict_resid(f,v,x))
        np.savez_compressed(R/f'resid_{stage}.npz',**bank)
        tab=metrics24(d,bank);tabs.append(tab)
    q=pd.concat(tabs)
    save(q,'表389_控制预测睡眠后各类个体访谈证据的增量')
    a=q.query('mode=="all"').pivot(index='arm',columns='stage',values=['F','F_mae','I','A','three'])
    print('positive',(a.min(1)>0).sum())
    print(a[a.min(1)>0].sort_values(('three','interview'),ascending=False).head(5).round(5))
if __name__=='__main__':
    with threadpool_limits(1):inspect_resids()
