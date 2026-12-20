"""Development screen. Do not apply this search to any other split."""
from person20_model import Shared,kernel_inputs,join,mean_profile,SCREEN
import numpy as np
import pandas as pd
from profile19_study import get_inputs,load_folds,macro_ccc,O
from threadpoolctl import threadpool_limits

def screen(return_predictions=False):
    pid,y,sig,_=get_inputs('original')
    x=kernel_inputs('source',pid)
    np.testing.assert_allclose(sig,x['local'],rtol=0,atol=1e-6)
    z={}
    for seed,tr,te,inner,s,u,q,b,w in load_folds('original',pid):
        temp=mean_profile(y[tr].mean(0),u)
        arms={'template':temp,'original':q,'shrink75':.25*q+.75*temp}
        for keys in SCREEN:
            f=join(x,keys)
            m=Shared.train(y[tr],f[tr])
            arms[keys]=m.predict(f[te],u)
        for name,p in arms.items():
            assert np.max(abs(p.sum(1)-u))<1.e-8
            dest=z.setdefault(name,{}).setdefault(seed,np.full_like(y,np.nan))
            assert np.isnan(dest[te]).all()
            dest[te]=p
    if return_predictions:return y,{k:np.stack(list(v.values())) for k,v in z.items()}
    out=report(y,{k:np.stack(list(v.values())) for k,v in z.items()})
    out.to_csv(O/'表228_个人证据候选_开发集三次五折.csv',encoding='utf-8-sig',float_format='%.9f',index=False)
    print(out.sort_values('mse')[['arm','mse','mae','item_ccc','gain_template','low_template','gain_shrink75','low_shrink75']].round(6).to_string(index=False))
def report(y,z):
    draws=np.random.default_rng(7453).integers(len(y),size=(9999,len(y)))
    err={k:np.square(v-y).mean(2) for k,v in z.items()}
    rows=[]
    for name,p in z.items():
        v=err[name]
        assert np.isfinite(p).all()
        row=dict(arm=name,n=len(y),repeats=len(p),mse=v.mean(),mae=abs(p-y).mean(),item_ccc=macro_ccc(y,p))
        for ref in ['template','shrink75','local']:
            d=err[ref]-v
            lo,hi=np.quantile(d.mean(0)[draws].mean(1),[.025,.975])
            row.update({'gain_'+ref:d.mean(),'low_'+ref:lo,'high_'+ref:hi,'repeats_better_'+ref:sum(d.mean(1)>1e-9)})
        rows.append(row)
    return pd.DataFrame(rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):screen()
