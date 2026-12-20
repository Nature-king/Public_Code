"""Halfway between a local contrast and an expression of preserved ability.
Post-hoc because the two arms' outcomes have been observed."""
from counter23 import offset_controls
from specific23 import groups_for
from crossfit23 import *
from axesrisk23 import stats
def gap(z,p,r=1.):
    return pair(z,(difference(z)+r*difference(p))*.5)
def hybrid(x,b):
    q=x['exact'];e=x['neutral']
    z={'neutral':e,'exact':q,'denial':b['denial'],'hybrid':gap(q,b['denial']),
        'half_only':gap(q,e),'reverse':gap(q,b['denial'],-1.),'all_three':.5*(q+b['complete'])}
    for k,v in b.items():
        if k.startswith('shift'):z[k]=gap(q,v)
    for k,v in z.items():
        assert v.min()>=-1.e-8 and v.max()<=3+1.e-8
        np.testing.assert_allclose(v.sum(-1),e.sum(-1),rtol=0,atol=1.e-9)
        if k not in ('neutral','denial','all_three'):np.testing.assert_allclose(v[...,2],q[...,2],rtol=0,atol=1.e-9)
    return z
def projected(x,a,ref,te,w,base):
    # Match questions23.residual_score exactly, with weighted reference rows.
    wt=w[:,:,None]*a[ref][None]
    wt=wt/wt.sum(1,keepdims=True).clip(1.e-9)
    center=wt.transpose(0,2,1)
    mu=np.sum(wt*x[ref],axis=1)
    sd=np.sqrt(np.sum(wt*(x[ref]-mu[:,None])**2,axis=1)).clip(.02)
    dv=np.clip((x[te][None]-mu[:,None])/sd[:,None],-2.5,2.5)*a[te][None]
    return pair(base,.05*difference(dv)),project(.05*(dv-dv.mean(2,keepdims=True)),base)
def task(folds,mode,tag,detail=True):
    d=target_data();data,a=offset_controls();y=d.labels[:,FOCUS]
    seen=np.bincount(np.concatenate([te for _,te in folds]),minlength=76)
    results={};n=(seen>0).sum()
    for ref,te in folds:
        x,t=one(te,ref,mode,False)
        w=np.full((1,len(ref)),1./len(ref))
        bank={}
        for k in ['denial']+(['shift'+str(z) for z in range(1,12)] if detail else []):
            delta,q=projected(data[k],a[k],ref,te,w,x['neutral'][None])
            bank[k]=delta[0]
            if k=='denial':bank['complete']=q[0]
        allz=hybrid(x,bank)
        e=x['neutral']-y[te]
        for k,v in allz.items():
            err=v-y[te]
            val=stats(e**2-err**2,abs(e)-abs(err))
            results.setdefault(k,np.zeros(6))[:]+=(val/seen[te,None]).sum(0)/n
    out=[]
    for k,g in results.items():
        z=g-results['exact'];h=g-results['half_only']
        out.append(dict(stage=tag,n=n,arm=k,**dict(zip(['gain','pair_gain','interest','fatigue','attention','mae_gain'],g)),
            over_exact=z[0],mae_over_exact=z[-1],over_half=h[0],mae_over_half=h[-1]))
    return out
def main():
    records=[]
    for tag in ['TAV43','T43','T33','provided_clean']:
        f,m=groups_for(tag);records.extend(task(f,m,tag))
    out=pd.DataFrame(records)
    orig=pd.read_csv(next(O.glob('表367_*'))).query("arm=='denial'")
    np.testing.assert_allclose(orig.gain,out.query("arm=='denial'").gain,atol=1.e-8,rtol=0)
    save(out,'表368_两种兴趣疲劳分差等权组合与错位问题对照')
    d=target_data();mask=d.group.astype(int)+2*(np.arange(76)>=43);r=[]
    for seed in range(23,43):
        folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.arange(76),mask))
        r.extend(task(folds,'T',f'repeat_{seed}',False))
    save(r,'表369_组合分差与缩小修正量的重复20次比较')
    print(out.query("arm in ['exact','hybrid','half_only','all_three'] and stage!='T43'").iloc[:,:11].round(6).to_string(index=False))
    print('better than shifts',[(tag,sum(a.query("arm.str.startswith('shift')",engine='python').gain<a.query("arm=='hybrid'").gain.iloc[0])) for tag,a in out.groupby('stage')])
    print(pd.DataFrame(r).query("arm=='hybrid'").iloc[:,3:].agg(['mean','min',lambda x:sum(x>1.e-8)]).round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):main()
