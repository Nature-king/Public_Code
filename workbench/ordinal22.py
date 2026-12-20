"""Symmetric conditional loss and moment agreement inside the pointwise protection interval."""
from safe22 import *
from behavior22 import measurements,grams
from scipy.special import expit
def design(pid):
    d=db(pid);d.av=measurements(pid)
    return d
def posterior(K,u,y,s):
    n=len(y)
    # Shared kernel across all PHQ score thresholds. Repair non-monotone
    # exceedance probabilities by sorting, then reconstruct a valid distribution.
    truth=(y[:,None]>=np.arange(1,25)).astype(float)
    avg=truth.mean(0)
    A=K[:n]+4.*np.eye(n)
    w=solve(A,truth-avg,assume_a='pos')
    exceed=np.sort(np.clip(avg+K[n:]@w,0.,1.),axis=1)[:,::-1]
    prob=-np.diff(np.column_stack([np.ones(len(s)),exceed,np.zeros(len(s))]),axis=1)
    assert prob.min()>=0.
    np.testing.assert_allclose(prob.sum(1),1.,atol=1.e-9)
    c=ccc_across_rows(y,u)
    mu=y.mean()
    expectation=exceed.sum(1)
    top=mu+(expectation-mu)/c
    # Clip desired shifts by the original prediction and the nearest boundary.
    step=protect(s,top)-s
    quantile=(exceed>.5).sum(1)
    median=protect(s,quantile)-s
    both=np.sign(step)*np.minimum(abs(step),abs(median))
    # Penalize large changes even when the two criteria agree.
    bound=np.clip(both,-1,1)
    # Evaluate the expected gain for a one-point step and use only when both gains are positive.
    towards=np.clip(step,-1,1)
    r=np.arange(25)
    ma=np.sum(prob*(abs(s[:,None]-r)-abs((s+towards)[:,None]-r)),axis=1)
    weighted=np.where(ma>0,towards,0)
    return dict(agree=s+bound,soft=s+weighted,median=s+np.clip(median,-1,1))

def predict_more(feat,cv,q,tr,te,labels,keys=None):
    n=len(tr);u=cv.sum(1);s=q.sum(1)
    kernels,_=structure(feat,cv,q,tr,te)
    A=grams(feat.av,tr,te)
    # Keep the scalar score basis. Scale each modality block equally.
    base=kernels['score'];text=kernels['text']-base
    kernels.update(movement=base+A['av_changes'],physical=base+A['av'],avcue=kernels['paired']+.5*A['av'],
                   fusion=kernels['joint']+.5*A['av'],fatigue=base+A['voice_change'])
    out={'primary':s}
    for key,K in kernels.items():
        if keys is not None and not any(name.startswith(key+'_') for name in keys):continue
        for arm,p in posterior(K,u,labels,s).items():
            name=key+'_'+arm
            if keys is None or name in keys:out[name]=p
    for p in out.values():check(s,p)
    return out

def screen_more():
    pid,*_=get_inputs('original')
    t,z=collect('original',design(pid),predictor=predict_more)
    a=report('original',t,z)
    save(a,'表295_保护区间内的有序分布与一致性开发对照')
    np.savez_compressed(OUT/'dev_cdf.npz',truth=t,**z)
    print(a.sort_values('MAE').iloc[:9,[1,4,5,10,11,12,13,14]].round(6).to_string(index=False))
    print(a.sort_values('CCC',ascending=False).iloc[:6,[1,4,5,10,11,12]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):screen_more()

