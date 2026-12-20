"""E-DAIC to CMDC, same adapted scores and reference groups as the preceding study.
Only source outcomes are used for learning. Double-resample target and reference rows.
"""
from person20_eval import (np,pd,threadpool_limits,save,Assignment,W,PersonalProfile,
      RelativeProfile,Allocator,get_inputs,kernel_inputs,pools,Specific,macro_ccc,ccc_across_rows)
from profile19_ablation import inner_items
from cross19_cmdc import project,read_table,target_labels
from types import SimpleNamespace
def prepare(f):
    pid,y,local,_=get_inputs('original')
    np.testing.assert_array_equal(y,f['train_y'])
    features=kernel_inputs('source',pid)['weighted']
    vec=pools('source',pid)['confident']
    oof=inner_items()
    main=PersonalProfile.fit(y,oof,features,vec)
    tied=PersonalProfile.fit(y,oof,features,vec,'tied')
    trend=Specific.train(y,oof,features)
    ref=Allocator.train(y,oof,features[:,:,:0])
    prior=RelativeProfile.fit(y,local)
    ids=np.r_[f['ids'],f['refs']]
    x=kernel_inputs('target',ids)
    sig=x['local'];feat=x['weighted']
    z=pools('target',ids)['confident']
    np.testing.assert_allclose(sig,f['frozen_l'][218:],rtol=0,atol=1.e-6)
    return SimpleNamespace(main=main,tied=tied,trend=trend,ref=ref,prior=prior,
                           old_signal=sig,feat=feat,vec=z)

def targets(f):
    ids=np.r_[f['ids'],f['refs']]
    with np.load(W/'shared_phq_cross_cohort/target_features.npz') as h:
        order={s:i for i,s in enumerate(h['pids'].astype(str))}
        take=[order[str(i)] for i in ids]
        assert len(set(take))==76 and not h['duplicate'][take].any()
        y=target_labels(f)
        np.testing.assert_array_equal(y,h['items'][take])
        return y,h['mdd'][take]

def predict(f,models,mode,te,ref,wt):
    name='frozen_'+mode+'_'
    s,q,upd,w=(f[name+c] for c in ['s','q','update','w'])
    total=(s[te]+s[43:].mean()-wt@s[ref,None]).clip(0,24)
    raw=q[te]+q[43:].mean(0)-(wt@q[ref])[:,None,:]
    d=upd[te]+f[name+'mu']-(wt@upd[ref])[:,None,:]
    old=project((raw+d).clip(0,3),total,w)
    m=project(np.broadcast_to(models.main.first.template,old.shape),total)
    def center(x):return x-x.mean(-1,keepdims=True)
    def shifted(z):return z[te][None]-(wt@z[ref])[:,None,:]
    def terms(learned):
        g=center((old-m)*learned.first.global_weight)
        loc=shifted(center(models.feat@learned.first.slope))
        sem=shifted(models.vec@learned.slope)
        off=project(m+g,total)
        step=project(m+g+loc,total)
        return project(step+sem,total),off,step,project(project(m+loc,total)+sem,total)
    final,off,step,isolated=terms(models.main)
    tied=terms(models.tied)[0]
    trend=models.trend.usual
    bank=dict(personal=final,original=old,template=m,shrink75=.75*m+.25*old,
              relative19=project(m+shifted(center(models.old_signal@models.prior.slopes)),total),
              no_semantics=step,retained_only=off,
              refit_no_added_local=project(m+center((old-m)*models.ref.global_weight),total),
              tied=tied,no_original_detail=isolated,usual=project(m+trend[0]+total[:,:,None]*trend[1],total),
              uniform=np.broadcast_to(total[...,None]/8.,old.shape))
    for arm,p in bank.items():
        assert p.min()>=-1e-8 and p.max()<=3+1e-8
        np.testing.assert_allclose(p.sum(2),total,rtol=0,atol=1e-8)
    return bank,total

def run():
    with np.load(W/'cmdc_residual_cache_local.npz',allow_pickle=False) as f:data={k:f[k] for k in f.files}
    models=prepare(data)
    y,groups=targets(data)
    ass=Assignment()
    draws=4999;rng=np.random.default_rng(190619)
    def samples(n):
        ix=rng.integers(n,size=(draws+1,n))
        ix[0]=np.arange(n)
        return ix,np.stack([np.bincount(v,minlength=n) for v in ix])/n
    ia,wa=samples(43);ib,wb=samples(33)
    a=np.arange(43);b=np.arange(43,76)
    results=[];effects=[];by=[];lookup=read_table(219)
    for tag,mode,te,ref,weights,index in [('TAV43','TAV',a,b,wb,ia),('T43','T',a,b,wb,ia),('T33','T',b,a,wa,ib)]:
        stats={}
        for start in range(0,draws+1,200):
            wt=weights[start:start+200];ix=index[start:start+200]
            bank,total=predict(data,models,mode,te,ref,wt)
            if start==0:
                point={k:p[0] for k,p in bank.items()}
                x,v=models.feat,models.vec
                direct=models.main.predict(point['original'],x[te],v[te],(x[ref],v[ref]))
                np.testing.assert_allclose(direct,point['personal'],rtol=0,atol=1e-8)
                ass.add(tag,0,y[te],groups[te],total[0],total[0],point,point['retained_only'])
                for j in range(8):
                    by.append(dict(group=tag,item=j+1,**{k:np.mean((v[:,j]-y[te,j])**2) for k,v in point.items()}))
            rr=np.arange(len(ix))[:,None]
            truth=y[te][ix]
            for name,p in bank.items():
                z=p[rr,ix]
                err=z-truth
                sq=err**2
                ccc=ccc_across_rows(truth.transpose(0,2,1),z.transpose(0,2,1)).mean(1)
                values=np.column_stack([sq.mean((1,2)),abs(err).mean((1,2)),ccc,np.delete(sq,2,axis=2).mean((1,2))])
                stats.setdefault(name,[]).append(values)
                if start==0:
                    results.append(dict(group=tag,method=name,n=len(te),n_ref=len(ref),mse=values[0,0],mae=values[0,1],
                      item_ccc=ccc[0],total_mae=np.mean(abs(total[0]-y[te].sum(1))),
                      total_ccc=ccc_across_rows(y[te].sum(1),total[0]),max_sum_diff=abs(z[0].sum(1)-total[0]).max()))
                    if name in ('original','template','shrink75','relative19'):
                        key={'original':'old','relative19':'relative'}.get(name,name)
                        old=lookup.query('group==@tag and method==@key').iloc[0]
                        np.testing.assert_allclose(values[0,:3],[old.mse,old.mae,old.item_ccc],rtol=0,atol=1e-8)
        full=np.vstack(stats['personal'])
        for refname,values in stats.items():
            if refname=='personal':continue
            diff=(np.vstack(values)-full)*[1.,1.,-1.,1.]
            for k,key in enumerate(['MSE','MAE','item_CCC','MSE_other7']):
                valid=diff[1:,k]
                lo,hi=np.nanquantile(valid,[.025,.975])
                effects.append(dict(group=tag,ref=refname,metric=key,n=len(te),draws=np.isfinite(valid).sum(),gain=diff[0,k],low95=lo,high95=hi))
        print(tag,pd.DataFrame(results).query('group==@tag and method in ["personal","shrink75","template","relative19","refit_no_added_local"]').iloc[:,[1,4,5,6,7]].round(6).to_string(index=False),flush=True)
    save(results,'表241_CMDC固定个人条目模型_无标签参照')
    save(effects,'表242_CMDC个人证据增量_双组重采样')
    save(by,'表243_CMDC个人证据增量_分项误差')
    c,d=ass.finish()
    save(c,'表244_CMDC个人条目预测_同分同组全部对象互换')
    save(d,'表245_CMDC个人条目预测_同分同组不重复互换')
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
