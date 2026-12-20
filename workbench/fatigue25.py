"""Identify the contribution of evidence independent of severity and sleep.
Use target-specific deviations along the fatigue axis, protecting the other item contrast.
"""
from episodes25 import *
from profile24 import deltas,blocks24,frozen_profile
from specific24 import residual_matrix
from residual24 import x_axis,projfit
from swap23 import stage_pairs,summarize
from evidence24 import sum_swaps
def fit_response(f,e,te=None,ref=None,which=None):
    Y=f.y;labels=np.column_stack((Y[:,3]-.5*(Y[:,0]+Y[:,6]),Y[:,3]))
    H={k:residual_matrix(Y,k) for k in ('ts','t','other')}
    # Forecast the fatigue-vs-others contrast and fatigue separately; no sleep score as a feature.
    result={}
    for key,v in e.items():
        if key=='coverage' or (which is not None and key not in which):continue
        a=v[f.tr];g=v if te is None else te[key];b=g[f.te];c=a if ref is None else g[ref]
        sd=a.std(0).clip(1.e-6)
        x=np.clip((a-a.mean(0))/sd,-4.,4.);z=np.clip((b-c.mean(0))/sd,-4.,4.)
        if x.shape[1]>40:x,z=residual(x,nuisance(f.tr,Y,'basic'),z)
        x,z=projfit(x,z,f.pred,f.u)
        p=16*np.sum(x*x)/len(x)
        raw=[]
        for k,Q in H.items():
            m=Q@x
            beta=solve(m@m.T+np.eye(len(x))*max(p,1.e-6),Q@labels,assume_a='pos')
            out=z@(m.T@beta)
            raw.append(.5*(out[:,0]*(2./3)+out[:,1]))
        result[key]=np.array(raw)
    return result
def scores25(f,b,h,share=True):
    base=b['no_sleep'];t=f.m.sum(1)
    # Fix I-A, isolate target-specific F shifts. The no-sleep ablation still
    # contains non-sleep evidence from earlier work, so also test a neutral F starting point.
    eq=fastproj(f.m+x_axis(base-f.m,'ia'),t)
    neutral=fastproj(f.m+x_axis(base-f.m,'ia')+.5*x_axis(base-f.m,'f'),t)
    result=dict(template=f.m,day=base,balanced=eq,half=neutral,old=f.p24,prior=f.last)
    for key,raw in h.items():
        for label,g in [('sleepmatch',raw[0]),('average',raw.mean(0))]:
            v=np.outer(g,[-.5,1.,-.5])
            for nm,p in [('day',base),('balanced',eq),('half',neutral)]:
                k='__'.join([key,label,nm])
                result[k]=fastproj(p+v,t)
    return result
def study():
    rows=[];sw=[]
    for tag in ('original','interview'):
        d=dev(tag);e=episodes('dev')
        with np.load(R/f'profile_{tag}.npz') as ht:z=dict(ht)
        def fun(f):
            h=fit_response(f,e)
            return scores25(f,{k:y[f.rep,f.row] for k,y in z.items()},h)
        b=stack_output(d,fun)
        rows.append(metrics24(d,b))
        np.savez_compressed(S/f'fatigue_{tag}.npz',**b)
    t=pd.concat(rows,ignore_index=True)
    save(t,'表429_分开日间活动与睡眠后疲劳个人证据的开发复核')
    rank=t.groupby('arm')[['F','F_mae','I','A','three']].min()
    print('positive',len(rank[rank.min(axis=1)>0]))
    print(rank.sort_values('F',ascending=False).head(5).round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):study()
