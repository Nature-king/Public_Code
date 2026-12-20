"""Prediction only. No evaluation labels enter features, profiles or totals."""
from types import SimpleNamespace
from scipy.special import softmax
from scipy.linalg import solve
from person20_eval import (W, PersonalProfile, RelativeProfile, kernel_inputs, pools, np)
from person20_model import CACHE,centered,reconcile,directional_channels
from person20_fit import Allocator,centers
from seven21_inputs import SEVEN as J, CACHE as NEW

def pr(a,t):
    return reconcile(a,t,np.ones(a.shape[1]))

def template(mu,t):
    return pr(np.broadcast_to(mu,(len(t),len(mu))),t)

def features(kind,pid):
    x=kernel_inputs(kind,pid)
    v=pools(kind,pid)['confident']
    with np.load(CACHE/(kind+'.npz')) as f:
        ix={str(k):i for i,k in enumerate(f['ids'])}
        take=np.asarray([ix[str(k)] for k in pid])
        assert len(set(take))==len(pid)
        old=f['slot'][take][:,J]
        emb=f['vectors'].astype(np.float32)
    with np.load(NEW/(kind+'.npz')) as f:
        slots,pos,prob,sim=[f[k][take] for k in ('slots','positions','probs','salience')]
    np.testing.assert_array_equal(slots[:,0],old)
    np.testing.assert_allclose(prob.sum(-1),1.,atol=2e-5)
    out=dict(prior=x['local'][:,J], legacy=x['weighted'][:,J])
    vec=dict(legacy=centered(v[:,J]))
    for j,key in enumerate(['matched','balanced']):
        p=prob[:,j].astype(float)
        nli=p[...,1]-p[...,0]
        d=.5*(nli[...,0]-nli[...,1])
        out[key]=directional_channels(d,pos[:,j])
        out[key+'_single']=directional_channels(nli[...,0],pos[:,j])
        att=softmax(3*abs(d),axis=2)
        vec[key]=centered(np.einsum('bkt,bktd->bkd',att,emb[slots[:,j]]))
        out[key+'_weighted']=directional_channels(6*d*att,pos[:,j])
        # A lexical contrast from a different set of probes, without NLI.
        h=sim[:,j].astype(float)
        contrast=.5*(h[...,0]+h[...,2]-h[...,1]-h[...,3])
        out[key+'_lex']=directional_channels(contrast,pos[:,j])
    out['merged']=np.concatenate([out[k] for k in ('matched','balanced')],axis=2)
    vec['merged']=.5*(vec['matched']+vec['balanced'])
    return SimpleNamespace(x=x['weighted'],v=v,raw=x['local'],f=out,vec=vec,
        overlap=(slots[:,0,:,: ,None]==slots[:,1,:,None,:]).any(-1).mean(-1))

def semantic(trvec,tevec,res,ref=None):
    mu=trvec.mean(0)
    z=(trvec-mu).reshape(-1,trvec.shape[-1])
    gram=z.T@z
    coef=solve(gram+64.*np.trace(gram)/len(z)*np.eye(len(gram)),z.T@res.reshape(len(z),-1),assume_a='pos')
    return (tevec-(mu if ref is None else ref.mean(0)))@coef

VIEWS=('legacy','matched','balanced','merged')
# First pass compares only seven-item learners. Baselines all use the same sleep.
POOL=['template','quarter','personal','relative19','retained','transport']+[
            prefix+k for k in VIEWS for prefix in ['local_','shared_','text_']]

def predict(y,cv,q,tr,te,source,test=None,ref=None,personal=None,rel=None):
    if test is None:test=source
    assert len(tr)==len(y)==len(cv) and len(te)==len(q)
    if test is source:assert not np.intersect1d(tr,te).size and ref is None
    elif ref is not None:assert not np.intersect1d(ref,te).size
    def reference(z):return None if ref is None else z[ref]
    total=q.sum(1)
    if personal is None:
        profiles=PersonalProfile.fit(y,cv,source.x[tr],source.v[tr])
        personal=profiles.predict(q,test.x[te],test.v[te],None if ref is None else (test.x[ref],test.v[ref]))
    if rel is None:
        rel=RelativeProfile.fit(y,source.raw[tr]).predict(total,test.raw[te],reference(test.raw))
    np.testing.assert_allclose(total,personal.sum(1),atol=2e-8,rtol=0)
    sub=(total-personal[:,2]).clip(0,21)
    y=y[:,J];cv=cv[:,J];t=cv.sum(1)
    base=template(y.mean(0),sub)
    q7=pr(q[:,J],sub)
    bank=dict(uniform=np.repeat(sub[:,None]/7,7,axis=1),template=base,original7=q7,quarter=.75*base+.25*q7,
        relative19=pr(rel[:,J],sub),personal=personal[:,J])
    # A total-only trend control and an unrestricted, regularized cross-item control.
    m=pr(centers(y),t)
    resid=centered(y-m)
    trend=np.polyfit(t-t.mean(),resid,1)[0]
    bank['trend']=pr(base+(sub-t.mean())[:,None]*trend,sub)
    g=cv-m
    gram=g.T@g
    rot=solve(gram+np.trace(gram)/7*np.eye(7),g.T@resid,assume_a='pos')
    bank['transport']=pr(base+(q7-base)@rot,sub)
    for key in ('retained',*VIEWS,'matched_single','balanced_single','balanced_weighted','balanced_lex'):
        z=source.f[key][tr] if key!='retained' else source.f['prior'][tr,:,:0]
        z2=test.f[key] if key!='retained' else test.f['prior'][:,:,:0]
        fit=Allocator.train(y,cv,z)
        def parts(a,x,rx=None):
            # The template width in the older routine is fixed to eight.
            m0=template(fit.template,a.sum(1))
            step=centered((a-m0)*fit.global_weight)
            local=(centered(x)-(fit.mu if rx is None else centered(rx).mean(0)))@fit.slope
            return m0,step,local
        m1,g1,d1=parts(q7,z2[te],reference(z2))
        pred=pr(m1+g1+d1,sub)
        bank['local_'+key if key!='retained' else key]=pred
        if key not in VIEWS:continue
        m0,g0,d0=parts(cv,z)
        train_pred=pr(m0+g0+d0,t)
        target=np.stack([resid,centered(y-train_pred)],axis=-1)
        v=test.vec[key]
        effect=semantic(source.vec[key][tr],v[te],target,reference(v))
        bank['text_'+key]=pr(base+effect[...,0],sub)
        bank['shared_'+key]=pr(pred+effect[...,1],sub)
        if key=='balanced':
            # Retain the trained coefficients. Perturb only the new branch.
            bank['flipped']=pr(m1+g1-d1-effect[...,1],sub)
            bank['off']=pr(m1+g1,sub)
            bank['rotated']=pr(m1+g1+np.roll(d1+effect[...,1],1,axis=1),sub)
    for k,p in bank.items():
        assert p.min()>-1e-8 and p.max()<3+1e-8
        np.testing.assert_allclose(p.sum(1),sub,atol=1e-8,rtol=0)
    return bank,personal[:,2].copy()

