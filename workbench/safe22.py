"""Learn which score movements help. At inference the only boundary input is the
original prediction. The projection is a deterministic absolute-error protection
for every outcome in the closed interval [10,14], not an empirical guarantee elsewhere."""
from focus22_features import OUT,W,inputs
from person20_eval import (np,pd,load_folds,group_rows,inner,threadpool_limits,get_inputs,save,ccc_across_rows,O)
from scipy.linalg import solve
from text20_multi import matrices,unit_gram
from score21_margin import views,build,train
from total21_model import metrics
from types import SimpleNamespace

def protect(u,v):
    return np.clip(v,np.minimum(u,14.),np.maximum(u,10.))
def check(u,v):
    assert np.isfinite(v).all() and v.min()>=-1e-9 and v.max()<=24+1e-9
    assert np.max(abs(v-protect(u,v)))<1.e-8
    for t in range(10,15):assert (abs(v-t)<=abs(u-t)+1e-8).all()
def db(pid):
    a=views(pid)
    b=inputs(pid,'source',False)
    z=np.column_stack([b[k].sum(-1) for k in ('single','dual','specific','lex')])
    return SimpleNamespace(paired=a['paired'],new=z,txt=matrices(pid))
def structure(feat,cv,q,tr,te):
    n=len(tr);u=cv.sum(1);s=q.sum(1)
    part=build(cv,q,feat.paired,tr,te)
    extra=build(cv,q,feat.new,tr,te)[:,5:]
    h=part[:,:5];z=part[:,5:]
    def gram(x):return x@x[:n].T
    text=.5*(unit_gram(feat.txt['clinical'],tr,te)+unit_gram(feat.txt['bge'],tr,te))
    base=gram(h)
    a=gram(z);b=gram(extra)
    return {'score':base,'paired':base+a,'new':base+b,'dual':base+.5*(a+b),
            'text':base+text,'joint':base+.5*a+.5*text,'all':base+(a+b+text)/3},part

def benefit(K,u,y,s):
    n=len(y)
    # Costs of moving UP or DOWN by an increment. Loss difference and
    # concordance gradient use only inner cross-fitted scores for training.
    c=ccc_across_rows(y,u)
    mu=y.mean();sd=y.std()
    delta=np.r_[0.,np.arange(.25,2.01,.25),-np.arange(.25,2.01,.25)]
    err=u-y
    mae=abs(err[:,None])-abs(err[:,None]+delta)
    target=np.column_stack((mae,y-u))
    # Fit regularized conditional gains, keeping the existing prediction as default.
    beta=solve(K[:n]+4*np.eye(n),target,assume_a='pos')
    estimate=K[n:]@beta
    a=estimate[:,:-1]
    grad=(estimate[:,-1]+(1.-c)*(s-mu))/sd
    b=grad[:,None]*delta-.5*c*delta**2/sd
    valid=((s[:,None]<10)&(delta>=0))|((s[:,None]>14)&(delta<=0))|(delta==0)
    def choose(g,ok):
        i=np.argmax(np.where(valid&ok,g-.25*delta**2,-np.inf),axis=1)
        return protect(s,s+delta[i])
    return {'both':choose(a+b,(a>=0)&(b>=0)),'sum':choose(a+b,True),
            'absolute':choose(a,True),'concordance':choose(b,True)}

def predict(feat,cv,q,tr,te,labels,keys=None):
    n=len(tr);u=cv.sum(1);s=q.sum(1)
    assert len(labels)==n and not np.intersect1d(tr,te).size
    kernels,X=structure(feat,cv,q,tr,te)
    bank={'primary':s}
    if keys is None or 'clip21' in keys:
        coef,failed=train(X[:n],labels,u,1.645)
        assert not failed
        bank['clip21']=protect(s,s+X[n:]@coef)
    for name,K in kernels.items():
        if keys is not None and not any(k.startswith(name+'_') for k in keys):continue
        for typ,v in benefit(K,u,labels,s).items():
            if name+'_'+typ not in (keys or [name+'_'+typ]):continue
            bank[name+'_'+typ]=v
    for p in bank.values():check(s,p)
    return bank

def collect(tag,feat=None,keys=None,predictor=predict):
    if tag=='official':assert keys is not None and len(keys)==1
    pid,y,*_=get_inputs(tag)
    if feat is None:feat=db(pid)
    ids=group_rows(tag,pid)
    out={}
    for i,(seed,tr,te,ins,s,u,q,b,w) in enumerate(load_folds(tag,pid)):
        cv=inner(tag,seed,i,tr,ins)
        np.testing.assert_allclose(u,q.sum(1),atol=1e-8,rtol=0.)
        z=predictor(feat,cv,q,tr,te,y[tr].sum(1),keys)
        for k,p in z.items():
            a=out.setdefault(k,{}).setdefault(seed,np.full(len(pid),np.nan))
            assert np.isnan(a[te]).all()
            a[te]=p
    z={k:np.stack(list(v.values()))[:,ids] for k,v in out.items()}
    t=y[ids].sum(1);mid=(t>=10)&(t<15)
    for k,v in z.items():check(z['primary'],v)
    return t,z
def report(stage,t,z):
    a=metrics(stage,t,z)
    m=(t>=10)&(t<15)
    v=z['primary']
    for i,row in a.iterrows():
        p=z[row.arm]
        gain=abs(t-v)-abs(t-p);cc=ccc_across_rows(t,p)-ccc_across_rows(t,v)
        a.loc[i,'joint_wins']=sum((gain.mean(1)>1e-9)&(cc>1e-9))
        a.loc[i,'n_changed_mean']=(abs(v-p)>1.e-8).sum(1).mean()
        a.loc[i,'mid_n']=m.sum();a.loc[i,'mid_better_mean']=(gain[:,m]>1e-8).sum(1).mean()
        a.loc[i,'mid_worse_mean']=(gain[:,m]<-1.e-8).sum(1).mean()
    assert a.mid_worse_mean.max()==0
    return a
def screen():
    t,z=collect('original')
    a=report('original',t,z)
    save(a,'表292_中间分组保护_分步收益开发对照')
    np.savez_compressed(OUT/'dev_steps.npz',truth=t,**z)
    print(a.sort_values('MAE').iloc[:12,[1,4,5,10,11,12,13,14]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):screen()

