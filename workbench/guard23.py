"""Protected score, independent of the three-item allocation.
Train only within folds. Compare learned conditional utility to agreement
between an alternative text, affect or video view and the current score model.
"""
from match23 import *
from scipy.special import expit
from score21_margin import build
from text20_multi import unit_gram
from safe22 import protect,check
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-8)
def load_view(pid,name,key):
    with np.load(W/'ext_cache'/f'edaic_{name}.npz') as f:
        lut={int(x):i for i,x in enumerate(f['pids'])}
        out=f[key][[lut[int(z)] for z in pid]].astype(float)
    assert np.isfinite(out).all()
    return out.reshape(len(pid),-1)
@lru_cache(None)
def views(level):
    pid=dataset('original').pid
    if level=='full':
        ids=groups('source')
        pid=np.r_[pid,ids[~np.isin(ids,pid)]]
    v=pool_features(level)
    z={k:v[k].reshape(len(pid),-1) for k in ('facet','content','aligned','nli22','affect','selftext','selftopic','tone','low','L4long','L12long','pacing','react','overview','evidence','stance','prosody','disc','polar')}
    z['paired']=v['cue21'].sum(-1)
    for n,s,k in [('bge','large','GP'),('clinical','clinical','GPc'),('e5','e5','GP'),('alt','whisper_text','GP'),('av','av','visual'),('deep','deepvis','deepvis'),('w2v','w2v','w2v'),('audio','av','audio')]:
        z[n]=load_view(pid,s,k)
    return z
def orthogonal_gram(v,f,kind='standard'):
    tr=f.tr;te=f.te;n=len(tr)
    z=StandardScaler().fit(v[tr]).transform(v[np.r_[tr,te]])
    z=np.clip(z,-4.,4.)
    if kind in ['protocol','basic']:
        nz=nuisance(tr,f.y,'interview' if kind=='protocol' else 'basic')
        z,zout=residual(z[:n],nz,z[n:]);z=np.vstack((z,zout))
    z=normalized(z)
    z-=z[:n].mean(0)
    return z@z[:n].T
FAMILIES={
 'words':('clinical','bge','e5','alt'),
 'person':('selftext','overview','selftopic'),
 'symptoms':('facet','content','nli22','paired'),
 'semantics':('evidence','polar','stance'),
 'sound':('low','tone','L4long','L12long'),
 'response':('affect','pacing','react','prosody'),
 'physical':('av','deep','w2v','audio'),
 'paired':('paired',),
 'clinical':('clinical',),
 'alternative':('alt',)}
def mean_kernel(v,f,names,kind):
    return np.mean([orthogonal_gram(v[k],f,kind) for k in names],axis=0)
def features_for(v,f,names,method='standard'):
    base=build(f.cv,f.q,v['paired'],f.tr,f.te)
    n=len(f.tr)
    def g(x):return x@x[:n].T
    trend=g(base[:,:5]);prior=g(base)
    d={}
    for name in names:
        if name=='score':d[name]=trend
        elif name=='prior':d[name]=prior
        else:d[name]=mean_kernel(v,f,FAMILIES[name],method)
    return trend,prior,d
def fit_kernel(K,lab,r=2.):
    n=len(lab)
    return K[n:]@solve(K[:n]+r*np.eye(n),lab,assume_a='pos')
def util(K,f,r=3.,level=0.):
    # Utility targets for a one-point adjustment in each direction.
    y=f.y.sum(1);p=f.pred;u=f.u
    c=float(ccc(y,p));avg=y.mean();sd=y.std()
    sig=np.array([1.,-1.])
    move=sig[None]
    mae=abs((y-p)[:,None])-abs((y-p)[:,None]-move)
    concord=(move*(y[:,None]-avg)-c*move*((p-avg)[:,None]+.5*move))/sd
    estimate=fit_kernel(K,np.c_[mae,concord],r)
    up=(u>14).astype(int);sg=sig[up];i=np.arange(len(u))
    a=estimate[i,up]
    b=estimate[i,2+up]
    h=np.maximum(0,np.minimum(a,b)-level)
    z=sg*np.minimum(1.,h*3.)
    return protect(u,u+z)
def regression(K,f,r=1.,aux=False):
    y=f.y.sum(1)
    values=y-y.mean()
    if aux:
        x=meta().pcl[f.tr];h=x.sum(1)
        t=(h-h.mean())/h.std()
        values=.5*(values+t*y.std())
    return y.mean()+fit_kernel(K,values,r)
def ordinal(K,f,r=2.,scale=1.):
    u=f.u;y=f.y.sum(1)
    H=(y[:,None]>=np.arange(1,25)).astype(float)
    P=H.mean(0)+fit_kernel(K,H-H.mean(0),r)
    # Sorting and clipping make the estimated survival function monotone before use.
    p=np.sort(np.clip(P,0,1),axis=1)[:,::-1]
    med=(p>.5).sum(1)
    c=ccc(y,f.pred);mu=y.mean()
    best=mu+(p.sum(1)-mu)/c
    md=protect(u,med)-u;cc=protect(u,best)-u
    delta=np.sign(cc)*np.minimum(abs(md),abs(cc))
    return u+np.clip(delta,-scale,scale)
def consensus(u,primary,alternative,strict=0.):
    a=primary-u;b=protect(u,alternative)-u
    return u+np.sign(a)*np.minimum(abs(a),np.maximum(abs(b)-strict,0))
def evalfold(v,f,arms=None):
    names=FAMILIES.keys() if arms is None else sorted(set(a.split('__')[0] for a in arms if '__' in a))
    B,P,G=features_for(v,f,names)
    m=ordinal(P,f,4.)
    out={'primary':f.u,'ordinal22':m}
    for name,k in G.items():
        def include(s):return arms is None or name+'__'+s in arms
        if include('direct'):out[name+'__direct']=ordinal(B+k,f,4.)
        if include('joint'):out[name+'__joint']=ordinal(P+k,f,4.)
        if include('utility'):out[name+'__utility']=util(P+k,f)
        if include('independent'):out[name+'__independent']=consensus(f.u,m,regression(k,f,.7),1.)
        if include('guarded'):out[name+'__guarded']=consensus(f.u,m,ordinal(B+k,f,4.))
        if include('ordinal'):out[name+'__ordinal']=consensus(f.u,ordinal(B+k,f,4.),regression(k,f,.7),1.)
    return out
def metrics(d,reg):
    y=d.Y.sum(1);mask=d.pid[d.idx]>=600
    for key,x in reg.items():
        for u,z in zip(reg['primary'],x):check(u,z)
    tab=tabscore(d.stage,y,reg)
    for name,cond in [('Auto',mask),('Manual',~mask)]:
        if not cond.any():continue
        g=tabscore(d.stage,y[cond],{k:x[:,cond] for k,x in reg.items()})
        take=['arm','mae_gain','ccc_gain','mid_gain','joint','moves','high_gain']
        tab=tab.merge(g[take].rename(columns={k:name+'_'+k for k in take[1:]}),on='arm')
    return tab
def screen_score():
    d=dataset('original')
    v=views('dev')
    reg=stack_output(d,lambda f:evalfold(v,f))
    np.savez_compressed(C/'guard_original.npz',**reg)
    tab=metrics(d,reg)
    save(tab,'表323_保护中间组的多视图支持与总分效用_原开发集')
    print('joint',len(tab.query("mae_gain>0 and ccc_gain>0 and Auto_mae_gain>0 and Auto_ccc_gain>0")))
    show(tab)
def show(tab):
    print(tab.query('ccc_gain>=0').sort_values('mae_gain',ascending=False).iloc[:10][['arm','mae_gain','ccc_gain','mid_gain','joint','moves','Auto_mae_gain','Auto_ccc_gain','Auto_moves']].round(5).to_string(index=False))
    print('by Auto')
    print(tab.query('mae_gain>0 and ccc_gain>0').sort_values('Auto_ccc_gain',ascending=False).iloc[:5][['arm','mae_gain','ccc_gain','joint','moves','Auto_mae_gain','Auto_ccc_gain','Auto_moves']].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):screen_score()

