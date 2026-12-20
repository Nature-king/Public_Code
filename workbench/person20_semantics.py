"""Single shared ridge for a symptom's retrieved turns relative to other symptoms.
Per-fold residual fitting based on the archived inner OOF primary predictions.
All model screening is restricted to the historical development splits.
"""
from person20_model import slots,centered,CACHE,kernel_inputs,mean_profile,Shared
from person20_fit import Allocator,inner,centers
from person20_screen import report
from person20_orthogonal import project
from profile19_study import O,get_inputs,load_folds
from threadpoolctl import threadpool_limits
from scipy.special import softmax
from scipy.linalg import solve
import pandas as pd
import numpy as np

def pools(view,pid):
    take,idx,pos,d,multi,sim,yes,no,off=slots(view,pid)
    with np.load(CACHE/(view+'.npz')) as f:emb=f['vectors'].astype(np.float32)
    def pool(a,weight):
        return centered(np.einsum('ijk,ijkd->ijd',weight,emb[a])).astype(float)
    rr=sim-sim.mean(1,keepdims=True)
    scores=rr[idx,np.arange(8)[None,:,None]]
    sd=np.stack([rr[off[i]:off[i+1]].std(0) for i in take])
    att=softmax(scores/sd.clip(1e-6)[...,None],axis=2)
    top=softmax(abs(d)*3,axis=2)
    idx2=np.stack([np.argsort(-rr[off[i]:off[i+1]],axis=0)[:6].T+off[i] for i in take])
    return {'mean':pool(idx,np.ones_like(d)/6),'specific':pool(idx,att),
            'confident':pool(idx,top),'reranked':pool(idx2,np.ones_like(d)/6)}
def run(return_predictions=False):
    pid,y,sig,_=get_inputs('original')
    vec=pools('source',pid)
    feat=kernel_inputs('source',pid)['weighted']
    z={}
    for i,(seed,tr,te,inside,s,u,q,b,w) in enumerate(load_folds('original',pid)):
        cv=inner('original',seed,i,tr,inside)
        m=mean_profile(y[tr].mean(0),u)
        model=Allocator.train(y[tr],cv,feat[tr])
        base=model.predict(q,feat[te])
        p={'template':m,'local':Shared.train(y[tr],sig[tr]).predict(sig[te],u),
           'shrink75':.25*q+.75*m,'pooled':base}
        targets=np.stack([centered(y[tr]-project(centers(y[tr]),inside)),centered(y[tr]-model.predict(cv,feat[tr]))],axis=-1)
        for name,a in vec.items():
            x=a[tr]-a[tr].mean(0)
            v=a[te]-a[tr].mean(0)
            x=x.reshape(-1,x.shape[-1])
            scale=np.square(x).sum(1).mean()
            gram=x.T@x
            rhs=x.T@targets.reshape(-1,2)
            for lam in [4.,16.,64.]:
                coef=solve(gram+lam*scale*np.eye(len(gram)),rhs,assume_a='pos')
                h=v@coef
                for j,(tag,init) in enumerate([('mean',m),('pooled',base)]):
                    p[f'{tag}_{name}_{int(lam)}']=project(init+h[:,:,j],u)
        for name,v in p.items():
            np.testing.assert_allclose(v.sum(1),u,rtol=0,atol=1e-8)
            z.setdefault(name,{}).setdefault(seed,np.full_like(y,np.nan))[te]=v
    bank={k:np.stack(list(v.values())) for k,v in z.items()}
    if return_predictions:return y,bank
    cat=report(y,bank)
    for i,r in cat.iterrows():
        gain=(np.square(bank['pooled']-y)-np.square(bank[r.arm]-y)).mean((0,1))
        cat.loc[i,'other7_vs_pooled']=np.delete(gain,2).mean()
    print(cat[['arm','mse','mae','item_ccc','low_template','low_shrink75','other7_vs_pooled']].sort_values('mse').head(12).round(6).to_string(index=False))
    cat.to_csv(O/'表233_条目相关话轮向量_共享预测与增量对照.csv',index=False,encoding='utf-8-sig',float_format='%.10f')
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
