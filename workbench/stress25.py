"""Exploratory, development-only. Protect the middle band compared to both pre-existing scores.
Subsamples of OOF predictions describe sensitivity, not new test sets.
"""
from evaluation25 import at,finalsum,DEV,endpoints,fastproj,np,pd,save,S,guard,stack_output,threadpool_limits
from base25 import reflected,groups24
from influence25 import measure,EPS
def protected(raw,base,old):
    lo=np.maximum(np.minimum(base,reflected(base)),np.minimum(old,reflected(old)))
    hi=np.minimum(np.maximum(base,reflected(base)),np.maximum(old,reflected(old)))
    assert (lo<=hi+1e-8).all()
    z=np.clip(raw,lo,hi)
    for p in [base,old]:guard(p,z)
    return z
def models(tag):
    assert tag in DEV
    d,b,h=at(tag)
    with np.load(S/f'devbridge_{tag}.npz') as q:r=q['robust']
    u=h['primary'].sum(-1);old=h['previous'].sum(-1)
    z=protected(r,u,old)
    p=d.p.copy();p[:,:, [0,3,6]]=b['prior']
    np.testing.assert_allclose(fastproj(p,old),h['previous'],atol=1.e-8)
    def apply(t):
        return stack_output(d,lambda f:finalsum(f,p[f.rep,f.row],b['model'][f.rep,f.row],t[f.rep,f.row],d.auto[f.row]))['combined']
    out=dict(primary=h['primary'],previous=h['previous'],locked=h['combined'],profile=apply(r),keep_items=fastproj(p,z),
             combined=apply(z))
    for k,v in out.items():
        assert v.min()>=-1.e-8 and v.max()<=3+1.e-8
        if k in ['keep_items','combined']:np.testing.assert_allclose(v.sum(-1),z,atol=1e-7,rtol=0)
    np.savez_compressed(S/f'development_candidate_{tag}.npz',**out)
    return d,out
def stats(y,v,ids,all_loo=True):
    # participants are sampled as blocks, retaining every repeat. [sample, repeat, participant]
    a=y[ids][:,None,:];b=v[:,ids].transpose(1,0,2)
    def ccc(m):
        t=m(a)*m(b)
        return (2*(m(a*b)-t)/np.maximum(m(a*a+b*b)-2*t,1e-10)).mean(1)
    def mean(x):return x.mean(-1)
    def loo(x):return (x.sum(-1,keepdims=True)-x)/(x.shape[-1]-1)
    loss=abs(a-b);dst=[-mean(loss).mean(1),ccc(mean)]
    if all_loo:dst.extend([-loo(loss).mean(1),ccc(loo)])
    return dst
def resample(d,out):
    rng=np.random.default_rng(251176);tab=[]
    select=[('all_56',np.arange(d.n),56),('auto_15',np.flatnonzero(d.auto),15)]
    for experiment,index,size in select:
        indices=np.stack([rng.choice(index,size=size,replace=False) for _ in range(4000)])
        u={}
        for ids in np.array_split(indices,20):
            scores={}
            for key,p in out.items():
                total=stats(d.Y.sum(1),p.sum(2),ids)
                item=np.mean([stats(d.Y[:,j],p[:,:,j],ids,False)[1] for j in range(8)],axis=0)
                scores[key]=total+[item]
            for key,ref in [('previous','primary'),('locked','primary'),('combined','primary'),('combined','previous')]:
                m,c,dm,dc,a=[s-t for s,t in zip(scores[key],scores[ref])]
                u.setdefault((key,ref),[]).append(np.c_[m,c,a,dm.min(1),dc.min(1)])
        for (key,ref),parts in u.items():
            z=np.concatenate(parts,0)
            def check(k):return (z[:,k]>EPS).all(1).mean()
            tab.append(dict(stage=d.stage,experiment=experiment,arm=key,ref=ref,n=size,source_n=len(index),draws=len(z),mae_rate=check([0]),ccc_rate=check([1]),
                       both=check([0,1]),all_three=check([0,1,2]),robust_both=check([0,1,3,4]),median_mae=np.median(z[:,0]),
                       median_ccc=np.median(z[:,1]),median_items=np.median(z[:,2])))
    return tab
def main():
    tabs=[[],[],[],[]];sensitivity=[];rate=[];counts=[]
    for tag in DEV:
        d,z=models(tag)
        for a,b in zip(tabs,endpoints(d,z)):a.extend(b)
        totals={k:p.sum(2) for k,p in z.items()}
        for mode,t in groups24(d):
            for ref in ['primary','previous']:
                sensitivity+=measure(d,totals,mode,t,'combined',ref)[0]
                mid=t&(d.Y.sum(1)>=10)&(d.Y.sum(1)<=14)
                assert np.min(abs(totals[ref][:,mid]-d.Y[mid].sum(1))-abs(totals['combined'][:,mid]-d.Y[mid].sum(1)))>=-1e-7
                # Total MAE, total CCC and macro item CCC must improve within the same repeat.
                from test24 import ccc
                def point(p):
                    y=d.Y[t];v=p[:,t];b=v.sum(2);a=y.sum(1)
                    return np.c_[-abs(b-a).mean(1),ccc(a,b),np.mean([ccc(y[:,j],v[:,:,j]) for j in range(8)],0)]
                delta=point(z['combined'])-point(z[ref])
                for rep,w in enumerate(delta):
                    counts.append(dict(stage=tag,mode=mode,rep=rep,ref=ref,mae_gain=w[0],ccc_gain=w[1],item_ccc_gain=w[2],all_three=int((w>EPS).all())))
        if tag!='interview':rate+=resample(d,z)
    names=['双重保护后的总分与条目成绩','双重保护各分组明细','双重保护八条目','双重保护按人区间','双重保护任意删人后增益','固定预测随机子样本敏感性','双重保护同一次三指标升降']
    for i,(rows,name) in enumerate(zip(tabs+[sensitivity,rate,counts],names),469):
        save(rows,'表'+str(i)+'_仅开发集的'+name)
    print(pd.DataFrame(tabs[0]).query('stage=="extra" and mode=="all"').iloc[:,[4,5,6,7,9,10,12,13]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):main()
