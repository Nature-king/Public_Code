"""Post-hoc direct transfer of one global/local agreement rule. No official data."""
from robust26 import *
from china26 import augment,fixed_data,target_data,groups_for,StratifiedKFold
def variants(p,local,bg):
    def share(a,b):
        return np.where(a*b>0,np.sign(a)*np.minimum(np.abs(a),np.abs(b)),0.)
    l,b=local[:,1],bg[:,1];h=share(l,b)
    z=dict(kept=p,local=move(p,.25*l),bg=move(p,.25*b),consensus=move(p,.25*h),
          mean=move(p,.125*(l+b)),reverse=move(p,-.25*h),fallback=move(p,.25*np.where(l*b>0,h,b)))
    # Orthogonal projection of joint three-item residual, with no transfer into the total.
    for k,v in [('joint',.5*(local+bg)),('joint_bg',bg),('joint_local',local),('joint_consensus',share(local,bg))]:
        z[k]=fastproj(p+.25*(v-v.mean(1,keepdims=True)),p.sum(1))
    for x in z.values():checkitems(x,p.sum(1))
    return z
def languages():
    d,tr,cv,*_=fixed_data();o=target_data()
    a=load('dev');b=load('cn')
    summary=[];test=[]
    def one(name,folds,mode):
        m=len(o.labels);seen=np.bincount(np.concatenate([q for _,q in folds]),minlength=m)
        acc={}
        for j,(ref,te) in enumerate(folds):
            assert not np.intersect1d(ref,te).size
            h,t=augment(ref,te,mode)
            f=NS(tr=tr,te=te,y=d.Y,cv=cv,pred=cv.sum(1),u=t)
            q=estimates(fit(f,a,b,ref))
            p=h['half'];models=variants(p,q['matched'][1],q['sham'][1])
            models['template']=h['neutral']
            if not name.startswith('repeat'):
                test.extend(stage_pairs(name,0,j,te,o.labels[te],t,o.group[te],models,[
                    (k,'kept',k) for k in models if k not in ('template','kept')]))
            for k,z in models.items():
                err=o.labels[te][:,SUB]-z
                acc.setdefault(k,np.zeros((m,6)))[te]+=np.c_[err**2,abs(err)]
        use=seen>0
        h={k:val[use]/seen[use,None] for k,val in acc.items()}
        for k,lab in [('kept','kept'),('local','add'),('bg','control')]:
            np.testing.assert_allclose(h[k][:,:3].mean(),row(498,stage=name,arm=lab).mse,rtol=0,atol=1.e-8)
        for k,x in h.items():
            s=h['template']-x;v=h['kept']-x
            gain=(v[:,1].sum()-v[:,1])/(len(x)-1)
            summary.append(dict(stage=name,arm=k,n=len(x),mse=x[:,:3].mean(),mae=x[:,3:].mean(),
                 I=s[:,0].mean(),F=s[:,1].mean(),A=s[:,2].mean(),F_mae=s[:,4].mean(),three=s[:,:3].mean(),
                 vs24_F=v[:,1].mean(),vs24_mae=v[:,3:].mean(),vs24_three=v[:,:3].mean(),loo_vs24_F=gain.min()))
    for key in ['provided_clean','TAV43','T43','T33']:one(key,*groups_for(key))
    codes=o.group.astype(int)+2*(np.arange(76)>=43)
    for i in range(23,43):
        f=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=i).split(np.arange(76),codes))
        one('repeat_'+str(i),f,'T')
    save(summary,'表540_中文个人语音和活动回答的独立与融合结果')
    save(sum_swaps(test),'表541_中文个人语音与活动差异融合的同分检验')
def english():
    tables=[];sw=[];interval=[]
    from residual26 import swap
    for stage in ('original','extra'):
        d,z=raw(stage);q=featurebank(stage)
        arr=study(d,z);prior=study2(d,z,arr)
        models=stack_output(d,lambda f:variants(f.b['no_resid'],estimates(lookup(f,q))['matched'][1],estimates(lookup(f,q))['sham'][1]))
        for k,u in [('bg','sham'),('local','model')]:
            np.testing.assert_allclose(models[k],d.full26[u],atol=1.e-8,rtol=0)
        s=arr['combined'].sum(-1)
        def mix(x):return .5*(x+(x.sum(0,keepdims=True)-x)/(len(x)-1))
        base=mix(z['previous'][:,:,3])
        out={}
        for k,h in models.items():
            x=z['combined'].copy();delta=mix(h-models['kept'])
            x[:,:,3]=np.clip(base+delta[:,:,1],0.,3.)
            if k.startswith('joint'):
                # Same budget, displace along interest-versus-attention axis before paying for the fixed fatigue change.
                da=.5*(delta[:,:,0]-delta[:,:,2])
                x[:,:,0]+=da;x[:,:,6]-=da
            out[k]=fixed(x,s)
            checkscore(d,out[k].sum(-1))
        for k,u in [('local','separate'),('bg','sham'),('kept','none')]:
            np.testing.assert_allclose(out[k],prior[u],atol=1.e-8,rtol=0)
        for mode,g in groups24(d):
            y=d.Y[g];p={k:v[:,g].mean(0) for k,v in out.items()}
            for k,val in p.items():
                err=(val-y)**2;ref=(p['kept']-y)**2
                tables.append(dict(stage=stage,mode=mode,arm=k,n=len(y),**met(y,val),
                     gain_I=(ref-err)[:,0].mean(),gain_F=(ref-err)[:,3].mean(),gain_A=(ref-err)[:,6].mean(),
                     gain_three=(ref-err)[:,SUB].mean(),changed=(np.abs(p['kept'][:,3]-val[:,3])>EPS).sum()))
            rng=np.random.default_rng(260344);w=rng.multinomial(len(y),np.ones(len(y))/len(y),9999)/len(y)
            for k in ('consensus','mean','joint'):
                for ref in ('kept','local','bg'):
                    vec=(p[ref][:,3]-y[:,3])**2-(p[k][:,3]-y[:,3])**2
                    l,h=np.quantile(w@vec,[.025,.975])
                    interval.append(dict(stage=stage,mode=mode,n=len(y),arm=k,ref=ref,gain=vec.mean(),lo=l,hi=h))
        d0=NS(**vars(d))
        for a,h in [('consensus','mean'),('joint','joint_bg')]:
            d0.full26=dict(no_resid=models['kept'],model=models[a],sham=models[h])
            for rec in swap(d0,z):
                rec['arm']=a if rec['arm']=='model' else h
                sw.append(rec)
    save(tables,'表542_开发分开融合后个人参考语音与局部差异')
    save(sw,'表543_开发个人参考语音与局部差异同分互换')
    save(interval,'表544_开发语音与局部差异的独立疲劳收益区间')
if __name__=='__main__':
    with threadpool_limits(1):
        english()
        print('E-DAIC done',flush=True)
        languages()
        print('CMDC done',flush=True)
