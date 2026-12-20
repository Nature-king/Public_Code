"""Separate reduced step magnitude, case selection and allocation with the same fixed fatigue updates."""
from cost26 import *
def run():
    d,tr,cv,*_=fixed_data();o=target_data()
    a=load('dev');b=load('cn');results=[];randomized=[]
    def one(name,folds,mode):
        m=len(o.labels);seen=np.bincount(np.concatenate([q for _,q in folds]),minlength=m);use=seen>0
        acc={};err={};draw=1999 if not name.startswith('repeat') else 0
        rng=np.random.default_rng(261234)
        if draw:paths=np.zeros((draw,m,8));maes=np.zeros(draw);mses=np.zeros(draw);budget=np.zeros(draw)
        for j,(ref,te) in enumerate(folds):
            assert not np.intersect1d(ref,te).size
            h,t=augment(ref,te,mode);f=NS(tr=tr,te=te,y=d.Y,cv=cv,pred=cv.sum(1),u=t)
            q=estimates(fit(f,a,b,ref))
            base=reconstruct(o,h,mode,te,ref,t)
            bank=allocate(base,.25*q['sham'][1,:,1],o.labels[ref],projected_reference(o,ref,mode))
            r0=bank['rank'];guarded=bank['guarded']
            mask=np.abs(guarded[:,3]-base[:,3])>EPS
            arm=dict(kept=base,guarded=guarded,rank=r0)
            for k in ['uniform','reverse']:
                x=np.where(mask[:,None],bank[k],base)
                np.testing.assert_allclose(x[:,3],guarded[:,3],rtol=0,atol=1.e-8)
                arm[k+'_matched']=x
            delta=r0-base
            step=delta[:,3]
            ratios=np.zeros_like(t)
            if draw:sample=np.zeros((draw,len(t)),bool)
            for positive in [True,False]:
                g=(step>EPS) if positive else (step< -EPS)
                if not g.any():continue
                cnt=mask[g].sum()
                ratios[g]=sum(abs(step[g&mask]))/sum(abs(step[g]))
                if draw:sample[:,g]=rng.random((draw,g.sum())).argsort(1)<cnt
            if draw:
                np.testing.assert_array_equal(sample.sum(1),np.full(draw,mask.sum()))
                xs=base[None]+sample[:,:,None]*delta[None]
                paths[:,te]+=xs
                er=xs-o.labels[te][None]
                maes+=np.sum(np.mean(abs(er),-1)/seen[te],-1)/use.sum()
                mses+=np.sum(np.mean(er**2,-1)/seen[te],-1)/use.sum()
                budget+=np.sum(abs(xs[:,:,3]-base[:,3])/seen[te],-1)/use.sum()
            arm['matched_budget']=base+ratios[:,None]*delta
            np.testing.assert_allclose(np.abs(arm['matched_budget'][:,3]-base[:,3]).sum(),np.abs(guarded[:,3]-base[:,3]).sum(),atol=1.e-7)
            for k,x in arm.items():
                checkitems(x,t)
                acc.setdefault(k,np.zeros((m,8)))[te]+=x
                e=x-o.labels[te];err.setdefault(k,np.zeros((m,16)))[te]+=np.c_[e*e,abs(e)]
        y=o.labels[use];n=len(y)
        p={k:x[use]/seen[use,None] for k,x in acc.items()}
        h={k:x[use]/seen[use,None] for k,x in err.items()}
        old=p['kept'];c0=macro_ccc(y,old[None]);v=h['kept']
        for k in ('kept','guarded','rank'):
            np.testing.assert_allclose(h[k][:,:8].mean(),row(548,stage=name,arm=k).MSE,atol=1.e-8,rtol=0)
        for k,x in h.items():
            dif=v-x;u=p[k];c=macro_ccc(y,u[None]);s=dif.mean(0)
            results.append(dict(stage=name,n=n,arm=k,F_mse=x[:,3].mean(),three_mse=x[:,SUB].mean(),MSE=x[:,:8].mean(),
                  MAE=x[:,8:].mean(),ccc=c,F=s[3],F_mae=s[11],other=s[R4].mean(),three=s[SUB].mean(),three_mae=s[np.array(SUB)+8].mean(),
                  all8=s[:8].mean(),mae_gain=s[8:].mean(),ccc_gain=c-c0,changed=(abs(u[:,3]-old[:,3])>EPS).sum()))
        if draw:
            preds=paths[:,use]/seen[use,None]
            cs=np.mean([cc(y[:,i],preds[:,:,i]) for i in range(8)],axis=0)
            own=row(548,stage=name,arm='guarded')
            for metric,v0,sim in [('MAE',own.mae_gain,v[:,8:].mean()-maes),('MSE',own.all8,v[:,:8].mean()-mses),('CCC',own.ccc_gain,cs-c0)]:
                lo,hi=np.quantile(sim,[.025,.975])
                randomized.append(dict(stage=name,n=n,metric=metric,draws=draw,observed=v0,mean_random=sim.mean(),lo=lo,hi=hi,
                   ref_ge_observed=(1+(sim>=v0-1.e-9).sum())/(draw+1)))
    for key in ['provided_clean','TAV43','T43','T33']:one(key,*groups_for(key))
    codes=o.group.astype(int)+2*(np.arange(76)>=43)
    for i in range(23,43):
        f=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=i).split(np.arange(76),codes))
        one('repeat_'+str(i),f,'T')
    save(results,'表556_中文固定改分对象与幅度后的均分和反序对照')
    save(randomized,'表557_中文同折同方向同人数随机选择对照')
    print(pd.DataFrame(results).query('stage=="provided_clean"')[['arm','F','other','all8','mae_gain','ccc_gain']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
