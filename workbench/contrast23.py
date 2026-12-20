"""Two orthogonal contrasts of a three-symptom profile.
The paired objective residualizes both the design and the labels against
training-only exact score strata. The deployed rule never needs observed totals."""
from base23 import *
from functools import lru_cache
from scipy.linalg import cho_factor,cho_solve
from scipy.stats import rankdata
U=np.array([[1.,1.],[-1.,1.],[0.,-2.]])/np.sqrt([2.,6.])
np.testing.assert_allclose(U.T@U,np.eye(2),atol=1.e-9)
SMALL=['facet','content','nli22','pacing','react','context','aligned']
BIG=['prosody','earlysign','embsign','topic','stance','evidence','polar']
MAIN=SMALL+BIG
GLOBAL=['tone','low','affect','overview']
def contrast_matrix(y,mode):
    n=len(y)
    t=y.sum(1)
    if mode=='ordinary':z=np.ones((n,1))
    elif mode=='matched':z=np.eye(25)[t.astype(int)]
    elif mode=='smooth':z=np.column_stack([np.ones(n),t,*[np.maximum(t-u,0) for u in (5.,10.,15.)]])
    elif mode=='ordinal':z=np.column_stack((np.ones(n),t))
    else:raise KeyError(mode)
    return np.eye(n)-z@np.linalg.pinv(z)
def prepare(x,h=None):
    # Center using training or the unused target reference. Scale once per channel.
    x=np.asarray(x)
    centered=x-x.mean(0)
    sd=np.sqrt(np.mean(centered*centered,axis=tuple(range(x.ndim-1)))).clip(1.e-6)
    def calc(v,r):
        return np.clip((v-r.mean(0))/sd,-4,4)/np.sqrt(x.shape[-1])
    return calc(x,x),calc
def fit_eye(x,b,y,R,share=True,reg=10.):
    # Multi-output contrast fit or common coefficient on item-specific observations.
    n=len(x)
    if share:
        F=np.einsum('ij,nid->njd',U,x).reshape(n*2,-1)
        G=np.einsum('ij,nid->njd',U,b).reshape(len(b)*2,-1)
        Z=(R@F.reshape(n,-1)).reshape(F.shape)
        Y=(R@(y[:,FOCUS]@U)).reshape(n*2,1)
    else:
        F=x.reshape(n,-1);G=b.reshape(len(b),-1)
        Z=R@F;Y=R@(y[:,FOCUS]@U)
    scale=(F*F).sum()/len(F)
    if scale<1.e-10:return np.zeros((len(b),3))
    if F.shape[1]<len(F):
        M=Z.T@Z+reg*scale*np.eye(F.shape[1])
        pred=G@solve(M,Z.T@Y,assume_a='pos')
    else:
        M=Z@Z.T+reg*scale*np.eye(len(Z))
        pred=G@Z.T@solve(M,Y,assume_a='pos')
    return pred.reshape(len(b),2)@U.T
def blocks(train,tgt,ref=None,share=True):
    if share:
        train=dcenter(train);tgt=dcenter(tgt)
        if ref is not None:ref=dcenter(ref)
    x,fn=prepare(train)
    return x,fn(tgt,train if ref is None else ref)
def allsteps(v,tr,te,y,test=None,ref=None,selected=None,swapped=False,mask=None):
    target=v if test is None else test
    if test is None:assert not np.intersect1d(tr,te).size
    if ref is not None:assert not np.intersect1d(te,ref).size
    R={k:contrast_matrix(y,k) for k in ('ordinary','matched')}
    # Split the same underlying feature set into clinical/context, voice, and global controls.
    out={}
    for view in MAIN+GLOBAL:
        for form in (['ind'] if view in GLOBAL else ['shared','ind']):
            keys=[(k,view+'_'+form+'_'+k) for k in R]
            if selected is not None and not any(name in selected for _,name in keys):continue
            z=target[view+'_swap'] if swapped and view+'_swap' in target else target[view]
            a=v[view][tr]
            x,b=blocks(a,z[te],None if ref is None else target[view][ref],form=='shared')
            for mode,key in keys:
                if selected is not None and key not in selected:continue
                out[key]=fit_eye(x,b,y,R[mode],form=='shared',reg=32. if form=='shared' else 16.)
    return out
def fit_one(data,selected=None):
    v=source_features('full' if data.stage=='official' else 'dev')
    def run(f):
        return allsteps(v,f.tr,f.te,f.y,selected=selected)
    return stack_output(data,run)
def project(delta,m):
    if isinstance(delta,dict):
        keys=list(delta)
        arr=np.stack([delta[k] for k in keys])
        out=fastproj(m+arr,np.broadcast_to(m.sum(-1),arr.shape[:-1]))
        return dict(zip(keys,out))
    return fastproj(m+delta,m.sum(-1))
def baselines(d):
    def one(f):
        x=f.pred;z=f.u
        def des(u):return np.column_stack((u,*[np.maximum(u-i,0) for i in [5.,10.,15.]]))
        X,fn=prepare(des(x));B=fn(des(z),des(x))
        Y=dcenter(f.y[:,FOCUS])
        step=B@solve(X.T@X+8.*np.eye(4),X.T@(Y-Y.mean(0)),assume_a='pos')
        return dict(score_template=project(step,f.m))
    return {'template':d.template,'prior22':d.old[:,:,FOCUS],'prior21':d.p21[:,:,FOCUS],**stack_output(d,one)}
def screen():
    d=dataset('original');steps=fit_one(d)
    np.savez_compressed(C/'development_contrasts.npz',**steps)
    reg={**baselines(d),**project(steps,d.template)}
    df=summary(d,reg)
    save(df,'表318_奖励精力与注意力的同分训练对照_原开发集')
    print('Top by both',flush=True)
    print(df.assign(minIF=df[['interest','fatigue']].min(axis=1)).sort_values('minIF',ascending=False).iloc[:12,[1,4,5,6,7,8,9,10,11]].round(6).to_string(index=False))
    print('Top by difference axis',flush=True)
    print(df.sort_values('gap',ascending=False).iloc[:5,[1,4,5,6,7,8,9,10,11]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):screen()

