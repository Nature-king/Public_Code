"""Check near-zero uplift: does a complementary view provide subject information beyond a constant veto?
Every proposal is clipped to the interval between u and its [10,14] projection.
"""
from guard23 import *
def only(K,f,r=.7):
    return regression(K,f,r)
def residualize(K,f):
    u=np.r_[f.pred,f.u];n=len(f.tr)
    x=np.column_stack((np.ones(len(u)),u,*(np.maximum(u-j,0) for j in [5,10,15])))
    a=np.linalg.pinv(x[:n])
    Z=K-x@a@K[:n]
    return Z-(Z@a.T)@x[:n].T
def auxiliary(K,f):
    return regression(K,f,.7,True)
def predict(v,f,keys=None):
    names=['semantics','sound','words','person','response']
    B,P,G=features_for(v,f,names)
    # Test complementary severity estimation and veto by independent evidence.
    u=f.u;y=f.y.sum(1);m=ordinal(P,f,4.)
    a=G['sound'];x=G['semantics']
    d=dict(words=G['words'],actions=x,voice=a,eyes=.5*(a+x),prosody=G['response'])
    # A feature set serving as the alternative has no access to the predicted total.
    vals={
        'mean':np.full(len(u),y.mean()),'evidence':only(x,f),'voice':only(a,f),
        'joint':only(.5*(a+x),f),'aux':auxiliary(x,f),
        'text':only(G['words'],f),
        'agreement':np.mean([only(k,f) for k in d.values()],0),
    }
    # Conditional residual support and complementary-probability controls.
    R=residualize(x,f)
    vals['residual']=u+fit_kernel(R,y-f.pred,1.0)
    base={'text':m,'sound':ordinal(P+a,f,4.),
          'paired':.5*(m+ordinal(P+a,f,4.))}
    out={'primary':u}
    for b,p in base.items():
        for name,val in vals.items():
            gate=b+'__'+name
            if keys is None or gate in keys:
                out[gate]=consensus(u,p,val,0. if name=='residual' else 1.)
    # Compare a magnitude restricted by a second estimate to an unfiltered movement.
    for name,k in [('text',P),('sound',P+a)]:
        for typ in ['scaled','strict','broad','voted','unsupported']:
            arm=name+'__'+typ
            if keys is not None and arm not in keys:continue
            if typ=='broad':out[arm]=consensus(u,ordinal(k,f,4.,2.),vals['evidence'],1.)
            elif typ=='voted':
                steps=[consensus(u,base[name],vals[t],1.)-u for t in ['evidence','voice','text']]
                out[arm]=u+np.median(steps,axis=0)
            elif typ=='scaled':
                pred=base[name]
                # Require independent support larger than the proposal, allowing a smooth transition.
                cred=expit(np.sign(pred-u)*(vals['evidence']-u)-1.)
                out[arm]=u+(pred-u)*cred
            elif typ=='strict':out[arm]=consensus(u,base[name],vals['evidence'],2.)
            else:out[arm]=base[name]
    return out
def loo(y,x,ind):
    p=x[:,ind];t=y[ind]
    n=len(t)-1
    def mean(a):return (a.sum(-1,keepdims=True)-a)/n
    ab=mean(p)*mean(t)
    return (2*(mean(p*t)-ab)/(mean(p*p)+mean(t*t)-2*ab)).mean(0)
def score_report(d,reg):
    tab=metrics(d,reg)
    w=d.pid[d.idx]>=600
    y=d.Y.sum(1);u=reg['primary']
    for name,sel in [('All',np.ones(d.n,bool)),('Auto',w)]:
        if sel.sum()<2:continue
        cc0=loo(y,u,sel);cb={};mb={}
        for k,x in reg.items():
            gain=(abs(u-y)-abs(x-y)).mean(0)[sel]
            cb[k]=np.min(loo(y,x,sel)-cc0)
            mb[k]=(gain.sum()-gain.max())/(len(gain)-1)
        tab[name+'_drop1_MAE']=tab.arm.map(mb)
        tab[name+'_drop1_CCC']=tab.arm.map(cb)
    return tab
def choices(tab):
    return tab.query('joint==3 and Auto_joint==3 and Manual_joint>=2 and All_drop1_CCC>0 and low_gain>=0 and high_gain>=-1.e-9').sort_values('mae_gain',ascending=False)
def main():
    d=dataset('original');v=views('dev')
    reg=stack_output(d,lambda f:predict(v,f))
    with np.load(C/'guard_original.npz') as chk:
        for k,b in [('ordinal22','text__unsupported'),('semantics__independent','text__evidence'),('sound__joint','sound__unsupported')]:
            np.testing.assert_allclose(reg[b],chk[k],atol=1.e-8,rtol=0)
    tab=score_report(d,reg)
    save(tab,'表331_总分调整的语义与语音交叉支持和逐人影响')
    np.savez_compressed(C/'support_original.npz',**reg)
    cols=['arm','mae_gain','ccc_gain','low_gain','high_gain','joint','Auto_joint','Manual_joint','All_drop1_CCC','Auto_drop1_CCC','moves']
    print('eligible',len(choices(tab)))
    print(choices(tab)[cols].head(8).round(6).to_string(index=False))
    print(tab[tab.arm.str.contains('mean|evidence|unsupported')][cols].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):main()

