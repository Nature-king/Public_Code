"""Answer-pooling robustness of the I-F contrast. Auxiliary symptom labels only inside fit."""
from balance23 import *
from repool23 import read as read_pool
POOL=('low','L4self','L4long','all3','L4center','L12self','L12long','tone','selftext','affect')
@lru_cache(None)
def pool_features(mode='dev'):
    side='target' if mode=='cn' else 'source'
    pid=groups(side) if mode=='cn' else dataset('original').pid
    if mode=='full':
        ids=groups('source');pid=np.r_[pid,ids[~np.isin(ids,pid)]]
    return {**source_features(mode),**read_pool(side,pid)}
def targets_for_contrast(y,tr,R):
    # Residualized PCL-C item 9 contributes relative interest only. No record linkage at prediction.
    p=meta().pcl[tr]
    gap=difference(y[:,FOCUS])
    z=p[:,8]-p.mean(1)
    # Calibration of the auxiliary signal into the target units uses TRAIN observations.
    aux=z@R@gap/max(z@R@z,1.e-6)
    compress=.5*gap+.5*aux*z
    return np.column_stack((gap,compress))
def delta(X,Z,tr,Y,cov,which):
    if cov!='plain':X,Z=residual(X,nuisance(tr,Y,cov),Z)
    R=contrast_matrix(Y,which);T=targets_for_contrast(Y,tr,R)
    x=R@X
    pen=(X*X).sum()/len(X)
    G=x@x.T
    coef=solve(G+16*pen*np.eye(len(G)),R@T,assume_a='pos')
    return Z@(x.T@coef)
def train(v,t,tr,te,y,ref=None,keys=None):
    out={}
    for view in POOL:
        if keys and not any(a.startswith(view+'-') for a in keys):continue
        a=v[view][tr];b=t[view][te]
        x,h=blocks(a,b,t[view][ref] if ref is not None else None,False)
        for cov in ['basic','rich']:
            if keys and not any(a.startswith(view+'-'+cov+'-') for a in keys):continue
            q=delta(x,h,tr,y,cov,'matched')
            for j,k in enumerate(['phq','aux']):
                key='-'.join([view,cov,k])
                if not keys or key in keys:out[key]=q[:,j]
    return out
def fit(d,keys=None):
    v=pool_features('full' if d.stage=='official' else 'dev')
    return stack_output(d,lambda f:train(v,v,f.tr,f.te,f.y,keys=keys))
def arms(m,p,raw):
    return {k:pair(p,.5*(difference(p)+difference(m)+h)) for k,h in raw.items()}
def subsets(d,reg):
    g=d.pid[d.idx]>=600
    table=[]
    for k,p in reg.items():
        m=d.template;y=d.Y[:,FOCUS]
        for name,sel in [('manual',~g),('auto',g)]:
            if not sel.any():continue
            gain=((m[:,sel]-y[sel])**2-(p[:,sel]-y[sel])**2).mean((0,1))
            gap=np.mean((difference(m[:,sel])-difference(y[sel]))**2-(difference(p[:,sel])-difference(y[sel]))**2)/4
            table.append(dict(arm=k,mode=name,n=sum(sel),interest=gain[0],fatigue=gain[1],attention=gain[2],gain=gain.mean(),gap=gap))
    return pd.DataFrame(table)
def trial():
    d=dataset('original');out=fit(d)
    np.savez_compressed(C/'development_pool.npz',**out)
    old=d.old[:,:,FOCUS];reg=dict(prior22=old,**arms(d.template,old,out))
    tab=summary(d,reg)
    stats=subsets(d,reg)
    save(tab,'表321_等时长和说话人权重的分差复核')
    save(stats,'表322_等时长分差按两类访谈拆分')
    q=tab.merge(stats.query("mode=='auto'")[['arm','interest','fatigue','gap']],on='arm',suffixes=('','_auto'))
    print(q.loc[q.arm.str.contains('basic-phq|prior22|rich-phq'),['arm','interest','fatigue','gap','interest_auto','fatigue_auto','gap_auto']].round(5).to_string(index=False))
    print(q.sort_values('IF_gain',ascending=False).iloc[:4,[1,4,5,6,7,8,9,10]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):trial()

