"""Use reference labels only. Compare the same cost allocation, fixed total and sleep in CMDC."""
from factor27 import *
from cost26 import stage_pairs8
from scipy.stats import rankdata
def rank_share(u,ry,rp):
    y=ry[:,R4];p=rp[:,R4];x=u[:,R4]
    diff=(u.sum(1)[:,None]-rp.sum(1)[None,:])/4.
    w=np.exp(-.5*diff**2);w/=w.sum(1,keepdims=True)
    local=w@y
    mse=local-x;mae=np.sum(w[:,:,None]*np.sign(y[None,:,:]-x[:,None,:]),axis=1)
    cy=y.mean(0);den=np.mean(p*p+y*y,axis=0)-2*cy*p.mean(0)
    rho=2*np.mean((p-p.mean(0))*(y-cy),axis=0)/den.clip(.01)
    concord=(local-cy-rho*(x-cy))/den.clip(.25)
    marg=np.stack([mae,mse,concord])
    r=np.mean(rankdata(marg,axis=-1)-1,0)
    return marg,r
def allocate_many(u,delta,ry,rp):
    marg,r=rank_share(u,ry,rp);x=u[:,R4];room=x.sum(1);v=u[:,3]
    a=np.clip(delta,np.maximum(-v,room-3.*len(R4)),np.minimum(3.-v,room))
    sg=-np.sign(a);rank=np.where(sg[:,:,None]>0,r,3-r)
    target=room-a
    z=np.broadcast_to(u,(*a.shape,8)).copy();z[:,:,3]+=a
    z[:,:,R4]=distribute(np.broadcast_to(x,(*a.shape,4)),target,2**rank)
    change=z[:,:,R4]-x
    safe=np.all((marg[None]*change[:,None]).sum(-1)>=-EPS,axis=1)
    guard=np.where(safe[:,:,None],z,u)
    return z,guard
def experiment(tag,folds):
    o=target_data();m=len(o.labels)
    seen=np.bincount(np.concatenate([q for _,q in folds]),minlength=m);g=seen>0
    sums={};err={};swaps=[]
    for j,(ref,te) in enumerate(folds):
        with np.load(X/f'cn_{tag}_{j}.npz') as file:a=dict(file)
        assert not np.intersect1d(ref,te).size
        np.testing.assert_array_equal(ref,a['ref']);np.testing.assert_array_equal(te,a['te'])
        base=a['p']
        keys=['legacy','legacy_local','stable','paired','dual','pair_global','dual_local','agreement','err_local','residual','err_reverse',
              'adaptive','adaptive_foil','adaptive_base','adaptive_full','adaptive_reverse','equal','dual_reverse','local','orthogonal']
        inc={k:a[k] for k in keys}
        inc.update(agree_flip=a['dual']-np.where(a['dual']*a['local']<0,a['local'],0),
                   conflict=a['dual']+np.where(a['dual']*a['local']<0,a['local'],0),
                   legacy_dual=.5*(a['legacy']+a['dual']),replicated=.5*(a['legacy']+a['agreement']))
        z,h=allocate_many(base,np.stack(list(inc.values())),o.labels[ref],a['pr'])
        out={'base':base}
        for i,k in enumerate(inc):
            out[k]=h[i];out['all_'+k]=z[i]
        np.testing.assert_allclose(h[0],allocate(base,inc['legacy'],o.labels[ref],a['pr'])['guarded'],atol=1e-8)
        if not tag.startswith('repeat'):
            comparisons=[(k,'base',k) for k in ('legacy','dual','agreement','err_local','replicated','residual','adaptive','adaptive_foil')]
            comparisons.extend([('err_local','residual','error_extra'),('agreement','dual','agreement_extra'),('adaptive','adaptive_base','increment')])
            swaps.extend(stage_pairs8(tag,0,j,te,o.labels[te],base.sum(1),o.group[te],out,comparisons))
        for k,x in out.items():
            checkitems(x,base.sum(1))
            np.testing.assert_allclose(x[:,[0,2,6]],base[:,[0,2,6]],atol=1e-9)
            e=o.labels[te]-x
            sums.setdefault(k,np.zeros((m,8)))[te]+=x
            err.setdefault(k,np.zeros((m,16)))[te]+=np.c_[e**2,abs(e)]
    p={k:x[g]/seen[g,None] for k,x in sums.items()};h={k:x[g]/seen[g,None] for k,x in err.items()}
    y=o.labels[g];v=h['base'];c0=macro_ccc(y,p['base'][None]);records=[];intervals=[]
    rng=np.random.default_rng(2712)
    if not tag.startswith('repeat'):w=rng.multinomial(len(y),np.ones(len(y))/len(y),9999)/len(y)
    def bootstrap(u):
        den=w@(y*y+u*u)-2*(w@y)*(w@u)
        return (2*(w@(y*u)-(w@y)*(w@u))/den.clip(1e-9)).mean(1)
    for k,x in h.items():
        dif=v-x;u=p[k];c=macro_ccc(y,u[None]);s=dif.mean(0)
        rec=dict(stage=tag,n=len(y),arm=k,F_mse=x[:,3].mean(),F_CCC=cc(y[:,3],u[:,3]),three_mse=x[:,SUB].mean(),MSE=x[:,:8].mean(),
                MAE=x[:,8:].mean(),ccc=c,F=s[3],F_mae=s[11],other=s[R4].mean(),three=s[SUB].mean(),
                three_mae=s[np.array(SUB)+8].mean(),all8=s[:8].mean(),mae_gain=s[8:].mean(),ccc_gain=c-c0,
                changed=(abs(u[:,3]-p['base'][:,3])>EPS).sum())
        rec['passes']=int(rec['F']>EPS and min(rec[j] for j in ('three','three_mae','all8','mae_gain','ccc_gain'))>=-EPS)
        if k=='legacy':
            a0=row(548,stage=tag,arm='guarded')
            for lab in ('F_mse','three_mse','MSE','MAE','ccc'):np.testing.assert_allclose(rec[lab],a0[lab],rtol=0,atol=1.e-8)
        if not tag.startswith('repeat') and k in ['legacy','agreement','dual','err_local','residual','replicated','adaptive','paired','stable','legacy_dual']:
            for ref0 in ['base','legacy','dual','residual']:
                e=h[ref0]-x
                for label,j in [('F',[3]),('MSE',range(8)),('other',R4),('MAE',range(8,16)),('CCC',None)]:
                    if j is None:pt=c-macro_ccc(y,p[ref0][None]);draws=bootstrap(u)-bootstrap(p[ref0])
                    else:vec=e[:,j].mean(1);pt=vec.mean();draws=w@vec
                    lo,hi=np.quantile(draws,[.025,.975])
                    intervals.append(dict(stage=tag,arm=k,ref=ref0,metric=label,gain=pt,lo=lo,hi=hi))
        records.append(rec)
    return records,intervals,swaps
def run():
    a=[];b=[];c=[]
    for k,f,m in cnfolds():
        v,w,h=experiment(k,f);a+=v;b+=w;c+=h
    save(a,'表568_中文共用的个人语音及局部修正与条目分配')
    save(b,'表569_中文个人语音和局部修正的配对区间')
    save(sum_swaps(c),'表570_中文同组同分语音与局部证据互换')
    q=pd.DataFrame(a);r0=q[~q.arm.str.startswith('all_')]
    print(r0[r0.stage.str.startswith('repeat')].groupby('arm').passes.sum().sort_values(ascending=False).head())
if __name__=='__main__':
    with threadpool_limits(1):run()
