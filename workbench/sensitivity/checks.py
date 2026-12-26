"""Aggregate paired checks. Never distribute the interview-level input arrays."""
from pathlib import Path
import numpy as np
import csv,sys
def ccc(x,y,axis):
    a=x.mean(axis,keepdims=True);b=y.mean(axis,keepdims=True)
    return 2*((x-a)*(y-b)).mean(axis)/(x.var(axis)+y.var(axis)+np.squeeze((a-b)**2,axis=axis))
def measure(y,p):
    y=np.broadcast_to(y,p.shape)
    x=y.sum(-1);z=p.sum(-1)
    a=x>=10;b=z>=10;t=(a&b).sum(1)
    auc=[]
    for scores,pos in zip(z,a):
        diff=scores[pos,None]-scores[~pos][None,:]
        auc.append((diff>0).mean()+.5*(diff==0).mean())
    return dict(total_MAE=abs(x-z).mean(),total_RMSE=np.sqrt(((x-z)**2).mean()),total_CCC=ccc(x,z,1).mean(),
        item_MSE=((y-p)**2).mean(),item_MAE=abs(y-p).mean(),item_CCC=ccc(y,p,1).mean(),
        accuracy=(a==b).mean(),F1=(2*t/(a.sum(1)+b.sum(1))).mean(),AUROC=np.mean(auc),
        precision=(t/b.sum(1)).mean(),recall=(t/a.sum(1)).mean(),specificity=(((~a)&(~b)).sum(1)/(~a).sum(1)).mean())
def paired(y,p,q):
    x=y.sum(1)
    def losses(z):
        return np.stack([((z-y)**2).mean((0,2)),abs(z-y).mean((0,2)),abs(z.sum(2)-x).mean(0)],1)
    contrast=losses(p)-losses(q)
    draws=np.random.default_rng(42).integers(0,len(y),size=(9999,len(y)))
    lo,hi=np.percentile(contrast[draws].mean(1),[2.5,97.5],axis=0)
    drop=(contrast.sum(0)-contrast)/(len(y)-1)
    return [dict(outcome=k,delta=d,lower=l,upper=h,drop_min=t.min(),drop_max=t.max(),drop_positive=int((t>0).sum()))
            for k,d,l,h,t in zip(['item_MSE','item_MAE','total_MAE'],contrast.mean(0),lo,hi,drop.T)]
def summary(file,loc):
    scores=[];diff=[]
    with np.load(file,allow_pickle=False) as z:
        for name in ['development','holdout','official']:
            data={k.split('__')[1]:z[k] for k in z if k.startswith(name+'__')}
            y=data.pop('truth')
            assert y.shape==({'development':218,'holdout':30,'official':56}[name],8)
            for k,v in data.items():
                assert v.shape==((3 if name=='development' else 1),*y.shape)
                assert v.min()>=-1.e-7 and v.max()<=3+1.e-7
                scores.append(dict(sample=name,model=k,**measure(y,v)))
            comps=[('base','refined'),('calibrated','refined'),('base','calibrated'),('uniform_base','uniform_refined'),('base','nested_both'),('base','nested_pair'),('base','nested_single')]
            for k in ['no_encoder','flat_role','no_sleep','no_direct','no_ia']:
                comps.extend([(k,'refined'),(k+'_fixed','full_fixed')])
            for k,v in comps:
                if k in data and v in data:
                    diff.extend(dict(sample=name,first=k,second=v,**row) for row in paired(y,data[k],data[v]))
    for name,rows in [('metrics',scores),('paired',diff)]:
        with open(loc/(name+'.csv'),'w',newline='',encoding='utf-8') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader()
            wr.writerows({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in r.items()} for r in rows)
if __name__=='__main__':summary(sys.argv[1],Path.cwd())
