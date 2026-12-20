"""Estimate gains beyond personal voice with a shared total. Pair comparisons never use a fit that included either subject."""
from voice27 import *
from audit26 import aggregate
from scipy.stats import binomtest
from transfer24 import augment,fixed_data,target_data,groups_for,StratifiedKFold
from cost26 import allocate,projected_reference,reconstruct,R4
from project26 import distribute
def make_index(d):
    pairs=[]
    for f in d.folds:
        h=f.row;y=d.Y[h];t=y.sum(1)
        mask=(t[:,None]==t)&(abs(f.s[:,None]-f.s)<=3.)&(d.auto[h,None]==d.auto[h])
        i,j=np.where(np.triu(mask,1))
        pairs.extend([(f.rep,min(a,b),max(a,b)) for a,b in zip(h[i],h[j])])
    if not pairs:return None
    a,i,j=np.array(pairs).T
    unique,q,cnt=np.unique(i*len(d.Y)+j,return_inverse=True,return_counts=True)
    ix=unique//len(d.Y);jx=unique%len(d.Y)
    def pool(x):
        return np.stack([np.bincount(q,weights=x[a,k])/cnt for k in (i,j)],1)
    return ix,jx,pool
def compare_pairs(d,allocation,compare,thorough=False):
    pq=make_index(d)
    if pq is None:return []
    i,j,pool=pq
    h={k:pool(v) for k,v in allocation.items()};t=d.Y.sum(1);F=d.Y[:,3]
    result=[]
    for mode,g in groups24(d):
        for cond in ['total','sleep']:
            use=g[i]&g[j]
            if cond=='sleep':use=use&(d.Y[i,2]==d.Y[j,2])
            if not use.any():continue
            ids=np.stack([i[use],j[use]],1)
            weights=(1./np.bincount(ids.ravel())[ids]);active=F[ids]
            for a,b in compare:
                m=h[b][use];delta=h[a][use]-m
                b1=m+delta;b2=np.clip(m+delta[:,::-1],0,3)
                for key in ['equal','observed']:
                    u,v=b1,b2
                    if key=='equal':
                        radius=np.minimum(abs(b1-m),abs(b2-m))
                        u=m+radius*np.sign(b1-m);v=m+radius*np.sign(b2-m)
                    e=(v-active)**2-(u-active)**2
                    rec=dict(stage=d.stage,mode=mode,group=cond,arm=a,ref=b,rule=key,people=len(np.unique(ids)),pairs=len(e),
                       active=(np.abs(e).sum(1)>EPS).sum(),different=(active[:,0]!=active[:,1]).sum(),gain=np.sum(e*weights)/weights.sum())
                    if thorough:
                        from collections import Counter
                        rec.update(aggregate(e.ravel(),weights.ravel(),t[ids.ravel()]))
                    result.append(rec)
    return result
def fitdev(stage):
    d,b,z=at(stage)
    h=devsignals(stage);cand=variants(h)
    base=z['previous'][:,:,3];offsets={'old_local':b['model'][:,:,1]-b['no_resid'][:,:,1],
           'old_reference':b['sham'][:,:,1]-b['no_resid'][:,:,1],**cand}
    t=z['previous'].sum(-1);y=d.Y[:,3]
    pred={k:np.clip(base+v,np.maximum(t-21.,0.),np.minimum(t,3.)) for k,v in offsets.items()}
    pred['none']=base
    for k in ['base','plain','smooth']:pred[k]=np.clip(base+.25*h[k][...,1],np.maximum(t-21.,0.),np.minimum(t,3.))
    pairs=[(k,'none') for k in pred if k!='none']
    for tag,ref in [('base','base'),('plain','plain'),('smooth','smooth')]:pairs.extend((k,ref) for k in pred if k.startswith(tag+'_'))
    pairs.extend((k,'base') for k in ['agreement','weighted','equal'])
    swaps=compare_pairs(d,pred,pairs)
    rows=[]
    for mode,g in groups24(d):
        y0=y[g];n=len(y0);v={k:x[:,g].mean(0) for k,x in pred.items()}
        for k,ref in pairs:
            u,b=v[k],v[ref];err=abs(b-y0)-abs(u-y0);mse=(b-y0)**2-(u-y0)**2
            l,c=deleted(y0,u[None],b[None],np.arange(n)[:,None])
            rows.append(dict(stage=stage,mode=mode,n=n,arm=k,ref=ref,F_CCC=cc(y0,u),F_MAE=abs(u-y0).mean(),F_MSE=((u-y0)**2).mean(),mse=mse.mean(),mae=err.mean(),ccc=cc(y0,u)-cc(y0,b),min_mae=l.min(),min_ccc=c.min(),min_mse=(mse.sum()-mse.max())/(n-1),win=(err>EPS).sum(),loss=(err< -EPS).sum()))
    return rows,swaps
def run():
    a=[];b=[]
    for stage in ('original','interview','extra'):
        rows,test=fitdev(stage);a.extend(rows);b.extend(test)
    save(a,'表563_开发个人语音和条件局部修正的逐人增益')
    save(b,'表564_开发局部修正在共同留出模型下的同分证据互换')
    print(pd.DataFrame(a).query('stage=="extra" and mode=="all" and ref=="none"').sort_values('mse',ascending=False).iloc[:5,[3,8,9,10]].to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
