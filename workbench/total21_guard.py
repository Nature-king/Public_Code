"""A constrained training loss. Severity strata are NEVER used to route cases at inference."""
from total21_model import (np,pd,threadpool_limits,design_items,metrics,minimize,BANDS,fit_all,
          group_rows,load_folds,ccc_across_rows,inner,inputs)
from person20_eval import get_inputs,save
from seven21_model import features,NEW
import json
VIEWS=('total','sorted','item','signed','evidence','joint')
RULES=('middle','bands')
def guarded(x,t,u,mode):
    n,d=x.shape
    c=float(ccc_across_rows(t,u));mu=t.mean();scale=t.std()
    base=np.hypot(u-t,.5)
    strata=[np.ones(n,dtype=bool),(t>=10)&(t<15)]
    if mode=='bands':strata+= [t<10,t>=15]
    group=np.stack([z/z.sum() for z in strata])
    def dif(w):
        a=x@w
        e=u+a-t
        loss=np.hypot(e,.5)
        delta=group@(loss-base)
        concord=(c*(a*a+2*a*(u-mu))-2*a*(t-mu)).mean()/(2*scale)
        grad=(group*(e/loss))@x
        cg=((c*(u+a-mu)-(t-mu))@x)/(scale*n)
        return np.r_[delta,concord],np.vstack((grad,cg))
    def obj(w):
        val,jac=dif(w)
        return val[0]+val[-1]+.05*w@w,jac[0]+jac[-1]+.1*w
    ans=minimize(obj,np.zeros(d),jac=True,method='SLSQP',constraints=[
        {'type':'ineq','fun':lambda w:-dif(w)[0],'jac':lambda w:-dif(w)[1]}],
        options={'maxiter':150,'ftol':1e-9})
    if not ans.success or dif(ans.x)[0].max()>1.e-6:raise RuntimeError((ans.message,dif(ans.x)[0]))
    return ans.x

def run(stage,chosen=None):
    if stage=='official' and not chosen:raise ValueError('Frozen arm required')
    pid,y,*_=get_inputs(stage)
    ix=group_rows(stage,pid)
    d=features('source',pid)
    raw=np.stack([d.f[k].sum(2) for k in ('matched','balanced')],axis=-1)
    bank={}
    for i,(seed,tr,te,ins,s,u,q,_,_) in enumerate(load_folds(stage,pid)):
        cv=inner(stage,seed,i,tr,ins)
        nn=len(tr);truth=y[tr].sum(1)
        np.testing.assert_allclose(q.sum(1),u,atol=1e-8,rtol=0.)
        pp=fit_all(cv,q,y[tr]) if stage=='original' else {'primary':u}
        base,ds=design_items(cv,q,y[tr])
        def strip(v):
            r=v-base@np.linalg.lstsq(base[:nn],v[:nn],rcond=1e-9)[0]
            return np.clip(r/r[:nn].std(0).clip(1.e-6),-3.,3.)/np.sqrt(r.shape[1])
        r=raw[np.r_[tr,te]]
        ds['signed']=strip(r.mean(1))
        ds['evidence']=strip(r.mean(2))
        ds['joint']=np.column_stack((ds['item'],ds['evidence']))/np.sqrt(2)
        for view in VIEWS:
            x=np.column_stack((base,ds[view]))
            for mode in RULES:
                key='guard_'+view+'_'+mode
                if chosen and key!=chosen:continue
                coef=guarded(x[:nn],truth,cv.sum(1),mode)
                pp[key]=np.clip(u+x[nn:]@coef,0.,24.)
        for k,val in pp.items():
            a=bank.setdefault(k,{}).setdefault(seed,np.full(len(y),np.nan))
            assert np.isnan(a[te]).all()
            a[te]=val
    z={k:np.stack(list(v.values()))[:,ix] for k,v in bank.items()}
    assert all(np.isfinite(p).all() for p in z.values())
    t=y[ix].sum(1)
    np.savez_compressed(NEW/('totals_'+stage+'.npz'),truth=t,**z)
    return metrics(stage,t,z)

def check(a):
    return a[(a.mae_gain>1.e-7)&(a.ccc_gain>1.e-7)&(a.middle_gain>1.e-7)].sort_values('MAE')
def main():
    dev=run('original')
    save(dev,'表270_总分校准与分组误差约束_原三次切分')
    print(dev[dev.arm.str.startswith('guard')].iloc[:,[1,4,5,10,11,12]].round(6).to_string(index=False),flush=True)
    eligible=check(dev)
    winner=eligible.iloc[0].arm if len(eligible) else 'primary'
    (NEW/'score_choice.json').write_text(json.dumps(dict(choice=winner,n=len(eligible))),encoding='utf-8')
    print('choice',winner,flush=True)
    extra=run('extra')
    held=run('interview')
    outputs=[extra,held]
    if winner!='primary' and winner in set(check(extra).arm):
        row=held[held.arm==winner].iloc[0]
        if row.mae_gain>=0 and row.ccc_gain>=0:outputs.append(run('official',winner))
    result=pd.concat(outputs,ignore_index=True)
    result['preselected']=result.arm==winner
    save(result,'表271_约束总分模型的复核和保留决定')
    print(result[result.arm.isin([winner,'primary'])].iloc[:,[0,1,4,5,8,10,11,12]].round(6).to_string(index=False),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()

