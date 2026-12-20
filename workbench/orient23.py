"""Reciprocal labelled-reference experiment, post hoc. No refitting on evaluated CMDC responses.
The sign is free to change only when the calibration group supplies outcomes.
"""
from fixed23 import *
from person20_cmdc import prepare as cnfit,targets as cnlabels,predict as cnbase
from scipy.stats import spearmanr
A=np.arange(43);B=np.arange(43,76)
@lru_cache(1)
def target_data():
    with np.load(W/'cmdc_residual_cache_local.npz') as f:data={k:f[k] for k in f.files}
    label,grp=cnlabels(data)
    return NS(d=data,labels=label,group=grp,model=cnfit(data),x=pool_features('cn'))
def training_slope(x,tr,y,key='basic',mode='matched'):
    mu=x.mean(0);sd=x.std(0).clip(1e-6)
    norm=sd*np.sqrt(x.shape[1]);F=np.clip((x-mu)/sd,-4,4)/np.sqrt(x.shape[1])
    z=nuisance(tr,y,key);dirs=z.T@F
    u,s,V=np.linalg.svd(dirs,full_matrices=False)
    V=V[s>s.max()*1.e-8]
    H=F-(F@V.T)@V
    Q=contrast_matrix(y,mode)
    X=Q@H
    Y=Q@difference(y[:,FOCUS])
    coef=X.T@solve(X@X.T+16*np.sum(H*H)/len(H)*np.eye(len(H)),Y,assume_a='pos')
    return NS(beta=coef-V.T@(V@coef),mu=mu,sd=sd)
@lru_cache(1)
def english_axis():
    d=dataset('original')
    return training_slope(pool_features('dev')['low'],np.arange(d.n),d.Y)
def transfer_score(feat,ref,w,axis):
    # Clip each standardized coordinate, exactly as in the English fixed estimator.
    m=w@feat[ref]
    return np.clip((feat[None]-m[:,None,:])/axis.sd,-4,4)@(axis.beta/np.sqrt(len(axis.beta)))
def template_cn(tag,te,ref,w):
    d=target_data()
    mode='TAV' if tag=='TAV43' else 'T'
    # The originally frozen model supplies a predicted total and sleep score.
    p,t=cnbase(d.d,d.model,mode,te,ref,w)
    subs=t-p['personal'][:,:,2]
    base=np.broadcast_to(d.model.main.first.template[[0,1,3,4,5,6,7]],subs.shape+(7,))
    z=fastproj(base,subs)
    return z[:,:,TARGET],t
def fit1(w,x,y):
    # Weighted slope of the signed subject-level contrast on the reference set.
    xm=(w*x).sum(1);ym=(w*y).sum(1)
    cov=(w*(y-ym[:,None])*(x-xm[:,None])).sum(1)
    var=(w*(x-xm[:,None])**2).sum(1)
    return cov/var.clip(1.e-9),xm,ym
def calibrate(m,x,te,ref,y,w,s,extra=False):
    # y is restricted to the reference group.
    assert len(y)==len(ref) and not np.intersect1d(ref,te).size
    y=difference(y[:,FOCUS])[None]
    sl,xm,ym=fit1(w,x[:,ref],y)
    shift=sl[:,None]*(x[:,te]-xm[:,None])
    base=ym[:,None]
    src=difference(m)
    values={'english':m,'no_ref_labels':pair(m,src+x[:,te]),
      'local_mean':pair(m,base),'calibrated':pair(m,base+.5*shift),
      'positive_only':pair(m,base+.5*(sl[:,None]>0)*shift),
      'slope_only':pair(m,src+.5*shift),'full_slope':pair(m,base+shift),
      'neutral':pair(m,np.zeros_like(src))}
    # A stronger comparator is conditionally centred on the text-only predicted total.
    st=np.broadcast_to(s[None],x.shape)
    st_sl,st_m,_=fit1(w,st[:,ref],y)
    t_pred=base+.5*st_sl[:,None]*(st-st_m[:,None])
    residual=y-t_pred[:,ref]
    part,mu,_=fit1(w,st[:,ref],x[:,ref])
    v=x-xm[:,None]-part[:,None]*(st-mu[:,None])
    b,_,_=fit1(w,v[:,ref],residual)
    values['local_score']=pair(m,t_pred[:,te])
    values['local_increment']=pair(m,t_pred[:,te]+.5*b[:,None]*v[:,te])
    if extra:
        assert len(w)==1
        def fresh(k):
            feat=target_data().x[k]
            a,h=blocks(feat[ref],feat[te],None,False)
            return pair(m,base+(h@a.T@solve(a@a.T+16*np.eye(len(a)),y.ravel()-ym[0],assume_a='pos'))[None])
        values['local_speech']=fresh('low')
        values['local_text']=fresh('selftext')
    return values,sl
def label_group(tag,te,ref,yr,w,extra=False):
    x=target_data().x
    s=transfer_score(x['low'],ref,w,english_axis())
    m,t=template_cn(tag,te,ref,w)
    pred,sl=calibrate(m,s,te,ref,yr,w,target_data().d['frozen_T_s'],extra)
    return pred,sl,s
def point(tag):
    a=cn_group(tag);d=target_data()
    te,ref=a.te,a.ref
    w=np.ones((1,len(ref)))/len(ref)
    p,sl,s=label_group(tag,te,ref,d.labels[ref],w,True)
    np.testing.assert_allclose(p['english'][0],a.m,rtol=0,atol=2.e-8)
    with np.load(C/f'symptoms_{tag}.npz') as f:np.testing.assert_allclose(p['no_ref_labels'][0],f['speech'],rtol=0,atol=1e-8)
    np.testing.assert_array_equal(d.labels[te],a.y)
    refgap=difference(d.labels[ref][:,FOCUS])
    testgap=difference(a.y[:,FOCUS])
    g=np.corrcoef(s[0,te],testgap)[0,1];r=np.corrcoef(s[0,ref],refgap)[0,1]
    stats=dict(stage=tag,n=len(te),n_ref=len(ref),slope=sl[0],coef=.5*sl[0],r_ref=r,r_test=g,spearman_ref=spearmanr(s[0,ref],refgap).statistic,
               spearman_test=spearmanr(s[0,te],testgap).statistic,ref_mean=refgap.mean(),test_mean=testgap.mean(),ref_input_sd=s[0,ref].std())
    np.savez_compressed(C/f'local_{tag}.npz',**{k:v[0] for k,v in p.items()})
    result=summary(NS(Y=a.y,stage=tag,n=len(te),reps=1,template=a.m[None]),p)
    for refname in ('local_mean','local_score'):
        for col in ['gain','interest','fatigue','gap','mae_gain']:
            result[refname+'_'+col]=result[col]-result.loc[result.arm==refname,col].values[0]
    result['n_ref']=len(ref)
    result['label_use']=[('none' if k in ('english','no_ref_labels','neutral') else 'other_group') for k in p]
    return result,stats
def main():
    rows=[];pars=[]
    for tag in ['TAV43','T43','T33']:
        tab,stat=point(tag)
        if tag!='T43':
            print(tag,tab[['arm','interest','fatigue','gain','local_mean_gain','local_mean_interest','local_mean_fatigue','local_mean_mae_gain']].round(5).to_string(index=False))
        rows.append(tab);pars.append(stat)
    save(pd.concat(rows,ignore_index=True),'表325_CMDC互换中文标注参照的分差模型_本地校准')
    save(pars,'表326_CMDC分差校准斜率与相关性诊断')
    print(pd.DataFrame(pars).round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):main()

