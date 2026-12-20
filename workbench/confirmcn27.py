"""Cross-check two fixed CMDC branches. Additional splits do not add people."""
from chinese27 import *
def fresh():
    o=target_data();codes=o.group.astype(int)+2*(np.arange(76)>=43)
    for i in range(27001,27021):
        yield 'new_'+str(i),list(StratifiedKFold(n_splits=5,shuffle=True,random_state=i).split(np.arange(76),codes)),'T'
def input0(tag,i,ref,te):
    path=X/f'cn_{tag}_{i}.npz'
    if not path.exists():
        assert tag.startswith('new_')
        d,tr,cv,*_=fixed_data();o=target_data()
        assert not np.intersect1d(ref,te).size
        h,t=augment(ref,te,'T');f=NS(tr=tr,te=te,y=d.Y,cv=cv,pred=cv.sum(1),u=t)
        effects=factors(components(f,'cn',ref))
        base=reconstruct(o,h,'T',te,ref,t)
        refp=projected_reference(o,ref,'T')
        np.savez_compressed(path,ref=ref,te=te,p=base,pr=refp,**effects)
    with np.load(path) as h:rec=dict(h)
    np.testing.assert_array_equal(rec['te'],te);np.testing.assert_array_equal(rec['ref'],ref)
    return rec
def test(tag,folds):
    m=76;seen=np.bincount(np.concatenate([te for ref,te in folds]),minlength=m);g=seen>0
    o=target_data();subjects=o.labels[g];n=len(subjects);err={};acc={};sw=[];rows=[];ci=[];items=[]
    keep=tag in ('provided_clean','T33','T43','TAV43')
    for j,(ref,te) in enumerate(folds):
        assert not np.intersect1d(ref,te).size
        a=input0(tag,j,ref,te);p=a['p']
        nm=['err_local','residual','err_reverse','adaptive','adaptive_base','adaptive_foil','adaptive_reverse','adaptive_full','local']
        z,e=allocate_many(p,np.stack([a[k] for k in nm]),o.labels[ref],a['pr'])
        bank={'base':p,**{'all_'+k:z[i] for i,k in enumerate(nm)},**{k:e[i] for i,k in enumerate(nm)}}
        # Hold the fatigue changes fixed, move the same mass through all remaining four items equally.
        for k in ['all_err_local','adaptive']:
            u=bank[k].copy();u[:,R4]=fastproj(p[:,R4],u[:,R4].sum(1))
            bank[k+'_equal']=u
        if keep:
            sw.extend(stage_pairs8(tag,0,j,te,o.labels[te],p.sum(1),o.group[te],bank,
                [('all_err_local','base','all_err_local'),('all_err_local','all_residual','local_step'),
                ('all_residual','base','global'),('adaptive','base','adaptive'),('adaptive','adaptive_base','adaptive_local')]))
        for k,x in bank.items():
            checkitems(x,p.sum(1))
            np.testing.assert_allclose(x[:,[0,2,6]],p[:,[0,2,6]],atol=1e-8,rtol=0)
            acc.setdefault(k,np.zeros((m,8)))[te]+=x
            d=x-o.labels[te];err.setdefault(k,np.zeros((m,16)))[te]+=np.c_[d**2,abs(d)]
    proj={k:x[g]/seen[g,None] for k,x in acc.items()}
    cost={k:x[g]/seen[g,None] for k,x in err.items()}
    v=cost['base'];cr=macro_ccc(subjects,proj['base'][None])
    for k,p in proj.items():
        x=cost[k];dd=v-x;h=dd.mean(0);c=macro_ccc(subjects,p[None])
        rec=dict(stage=tag,n=n,arm=k,F_mse=x[:,3].mean(),three_mse=x[:,SUB].mean(),MSE=x[:,:8].mean(),
            MAE=x[:,8:].mean(),ccc=c,F=h[3],F_mae=h[11],three=h[SUB].mean(),three_mae=h[np.array(SUB)+8].mean(),
            other=h[R4].mean(),all8=h[:8].mean(),mae_gain=h[8:].mean(),ccc_gain=c-cr)
        rec['passes']=int(rec['F']>EPS and min(rec[j] for j in ('three','three_mae','all8','mae_gain','ccc_gain'))>=-EPS)
        rows.append(rec)
        if not tag.startswith('new') and k in ['all_err_local','adaptive','base']:
            bench=row(568,stage=tag,arm=k)
            for key in ['MSE','F','MAE','ccc','other']:np.testing.assert_allclose(rec[key],bench[key],rtol=0,atol=1.e-8)
        for i in range(8):
            items.append(dict(stage=tag,n=n,arm=k,item=i+1,MSE=h[i],MAE=h[i+8],CCC=cc(subjects[:,i],p[:,i])-cc(subjects[:,i],proj['base'][:,i])))
    if keep:
        w=np.random.default_rng(272726).multinomial(n,np.ones(n)/n,9999)/n
        def boot(x):
            A=w@subjects;B=w@x;num=2*(w@(subjects*x)-A*B);den=w@(subjects*subjects+x*x)-2*A*B
            return (num/den.clip(1.e-9)).mean(1)
        for k,refs in [('all_err_local',['base','all_residual','all_err_reverse','all_err_local_equal']),('adaptive',['base','adaptive_base','adaptive_foil','adaptive_reverse','adaptive_equal'])]:
            for b in refs:
                d=cost[b]-cost[k]
                for name,idx in [('F',[3]),('three',SUB),('other',R4),('all8',range(8)),('mae',range(8,16)),('ccc',None)]:
                    if idx is None:
                        point=macro_ccc(subjects,proj[k][None])-macro_ccc(subjects,proj[b][None])
                        draws=boot(proj[k])-boot(proj[b])
                        deleted_i=np.stack([deleted(subjects[:,i],proj[k][None,:,i],proj[b][None,:,i],np.arange(n)[:,None])[1] for i in range(8)]).mean(0)
                    else:
                        vec=d[:,idx].mean(1);point=vec.mean();draws=w@vec;deleted_i=(vec.sum()-vec)/(n-1)
                    lo,hi=np.quantile(draws,[.025,.975])
                    ci.append(dict(stage=tag,n=n,arm=k,ref=b,metric=name,gain=point,lo=lo,hi=hi,min_delete=deleted_i.min(),loo_positive=(deleted_i>EPS).sum()))
    return rows,ci,items,sw
def run():
    z=[[] for _ in range(4)]
    for tag,folds,mode in [*cnfolds(),*fresh()]:
        for lst,values in zip(z,test(tag,folds)):lst.extend(values)
        if tag.endswith('0'):print(tag,flush=True)
    z[-1]=sum_swaps(z[-1])
    for i,(v,k) in enumerate(zip(z,['双批次重复与互留','按人重抽和逐人删除','逐项代价','双方同分互换']),582):save(v,'表'+str(i)+'_中文冻结两分支的'+k)
    q=pd.DataFrame(z[0]);print(q[q.stage.str.startswith('new_')].groupby('arm').passes.sum().loc[['all_err_local','adaptive']])
if __name__=='__main__':
    with threadpool_limits(1):run()
