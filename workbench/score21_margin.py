"""Buffer group constraints by the RMS training update / sqrt(group size).
This is a heuristic robustness penalty and has no out-of-sample guarantee.
Smoothing and constraints operate on unclipped training predictions.
"""
from total21_model import (np,pd,threadpool_limits,design_items,metrics,minimize,group_rows,
          load_folds,ccc_across_rows,inner)
from person20_eval import get_inputs,save,macro_ccc
from seven21_model import J, features,NEW,pr
import sys,json
METHODS=['paired','matched','balanced','shared','single','legacy','multilingual','total']
LEVELS=[1.,1.645]
def train(x,t,u,k):
    n,d=x.shape
    c=float(ccc_across_rows(t,u));mu=t.mean();scale=t.std()
    base=np.hypot(u-t,.5)
    mid=((t>=10)&(t<15)).astype(float)
    m=mid.sum();mid/=m
    assert m>=5 and 0<c<1
    def dif(w):
        a=x@w;e=u+a-t
        loss=np.hypot(e,.5)
        loss_d=loss-base;grad=e/loss
        concord=(c*(a*a+2*a*(u-mu))-2*a*(t-mu)).mean()/(2*scale)
        cg=((c*(u+a-mu)-(t-mu))@x)/(scale*n)
        rms=np.sqrt(mid@(a*a)+1.e-12)
        margin=k/np.sqrt(m)
        delta=mid@loss_d+margin*(rms-1.e-6)
        grad_m=(mid*(grad+margin*a/rms))@x
        return np.r_[loss_d.mean(),concord,delta],np.vstack((grad@x/n,cg,grad_m))
    def obj(w):
        r,g=dif(w)
        return r[0]+r[1]+.05*(w@w),g[0]+g[1]+.1*w
    ans=minimize(obj,np.zeros(d),jac=True,method='SLSQP',constraints=[
        {'type':'ineq','fun':lambda w:-dif(w)[0],'jac':lambda w:-dif(w)[1]}],
        options={'maxiter':180,'ftol':1.e-9})
    if (not ans.success and dif(ans.x)[0].max()>1.e-7) or dif(ans.x)[0].max()>1.e-6:
        return np.zeros(d),True
    return ans.x,False
def views(pid):
    from person20_model import kernel_inputs
    d=features('source',pid)
    z={k:v.sum(-1) for k,v in d.f.items()}
    mean=.5*(z['matched']+z['balanced'])
    return dict(paired=mean,matched=z['matched'],balanced=z['balanced'],
          shared=np.stack([z['matched'].mean(1),z['balanced'].mean(1)],axis=1),
          single=.5*(z['matched_single']+z['balanced_single']),
          legacy=z['prior'],multilingual=kernel_inputs('source',pid)['multi'][:,J].sum(-1),
          total=mean[:,:0])
def build(cv,q,r,tr,te):
    # No responses enter this construction.
    s=np.vstack((cv,q)).sum(1);n=len(tr)
    z=np.column_stack([s,*[np.maximum(s-k,0) for k in (5,10,15)]])
    base=np.column_stack((np.ones(len(s)),np.clip((z-z[:n].mean(0))/z[:n].std(0).clip(1.e-4),-3,3)/2))
    if r.shape[1]==0:return base
    values=r[np.r_[tr,te]]
    resid=values-base@np.linalg.lstsq(base[:n],values[:n],rcond=1.e-9)[0]
    return np.column_stack((base,np.clip(resid/resid[:n].std(0).clip(1.e-6),-3.,3.)/np.sqrt(values.shape[1])))
def run(stage,arms,main=None):
    if stage=='official' and (len(arms)!=1 or not main):raise ValueError('One locked score only')
    pid,y,*_=get_inputs(stage);ix=group_rows(stage,pid)
    v=views(pid);out={};counts={};items={}
    for i,(seed,tr,te,ins,s,u,q,b,w) in enumerate(load_folds(stage,pid)):
        cv=inner(stage,seed,i,tr,ins)
        np.testing.assert_allclose(q.sum(1),u,atol=1.e-8,rtol=0)
        pred={'primary':u}
        for view,k in arms:
            name=view+'_'+str(k)
            x=build(cv,q,v[view],tr,te)
            beta,no=train(x[:len(tr)],y[tr].sum(1),cv.sum(1),k)
            counts[name]=counts.get(name,0)+int(no)
            pred[name]=np.clip(u+x[len(tr):]@beta,0,24)
            if main==name:
                # Total reconciliation only for the frozen contender.
                items.setdefault(seed,np.full_like(y,np.nan))[te]=pr(q,pred[name])
        for key,p in pred.items():
            a=out.setdefault(key,{}).setdefault(seed,np.full(len(pid),np.nan))
            assert np.isnan(a[te]).all()
            a[te]=p
    z={k:np.stack(list(o.values()))[:,ix] for k,o in out.items()}
    t=y[ix].sum(1)
    if main:
        qs=np.stack(list(items.values()))[:,ix]
        np.testing.assert_allclose(qs.sum(2),z[main],atol=1e-8,rtol=0.)
        np.savez_compressed(NEW/('updated_'+stage+'.npz'),q=qs)
    dest='screen_margin_original.npz' if stage=='original' and main is None else 'margin_'+stage+'.npz'
    np.savez_compressed(NEW/dest,truth=t,**z)
    df=metrics(stage,t,z)
    df['fallbacks']=[counts.get(k,0) for k in df.arm]
    return df
def screen():
    trials=[(v,m) for v in METHODS for m in LEVELS]
    r=run('original',trials)
    save(r,'表272_双语有向证据与中间组安全余量_开发筛选')
    print(r.iloc[:,[1,4,5,8,10,11,12,13]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):screen()

