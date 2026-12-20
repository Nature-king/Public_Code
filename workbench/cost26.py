"""Local reference scoring; evaluated labels only enter the outer summary."""
from eight26 import *
from scipy.stats import rankdata
from project26 import distribute
R4=[1,4,5,7]
def projected_reference(o,ref,mode):
    n='TAV' if mode=='TAV43' else 'T'
    p,t=cnbase(o.d,o.model,n,ref,ref,np.full((1,len(ref)),1/len(ref)))
    sleep=p['personal'][0,:,2];t=t[0]
    ix=[0,1,3,4,5,6,7]
    base=np.broadcast_to(o.model.main.first.template[ix],(len(t),7))
    full=np.zeros((len(t),8));full[:,2]=sleep;full[:,ix]=fastproj(base,t-sleep)
    checkitems(full,t)
    return full
def allocate(u,delta,ry,rp):
    room=u[:,R4].sum(1);v=u[:,3]
    a=np.clip(delta,np.maximum(-v,room-3.*len(R4)),np.minimum(3.-v,room))
    y=ry[:,R4];p=rp[:,R4];x=u[:,R4]
    sg=-np.sign(a[:,None])
    diff=(u.sum(1)[:,None]-rp.sum(1)[None,:])/4.
    w=np.exp(-.5*diff**2);w/=w.sum(1,keepdims=True)
    local=w@y
    mse=sg*(local-x)
    mae=sg*np.sum(w[:,:,None]*np.sign(y[None,:,:]-x[:,None,:]),axis=1)
    cy=y.mean(0);den=np.mean(p*p+y*y,axis=0)-2*cy*p.mean(0)
    rho=2*np.mean((p-p.mean(0))*(y-cy),axis=0)/den.clip(.01)
    concord=sg*(local-cy-rho*(x-cy))/den.clip(.25)
    order=[rankdata(score,axis=1)-1 for score in (mae,mse,concord)]
    rank=np.mean(order,axis=0)
    def apply(scale):
        z=u.copy();z[:,3]+=a
        z[:,R4]=distribute(x,room-a,scale)
        checkitems(z,u.sum(-1))
        np.testing.assert_allclose(z[:,[0,2,6]],u[:,[0,2,6]],atol=1.e-9,rtol=0)
        return z
    best=apply(2.**rank)
    wr=abs(best[:,R4]-x)
    safe=np.all(np.stack([(wr*g).sum(1)>=-EPS for g in (mae,mse,concord)]),axis=0)
    return dict(kept=u,uniform=apply(None),rank=best,reverse=apply(2.**(3-rank)),
           mae=apply(2.**order[0]),ccc=apply(2.**order[2]),guarded=np.where(safe[:,None],best,u))
def stage_pairs8(tag,rep,seq,ids,y,aux,mode,profiles,comparisons):
    out=[];t=y.sum(1);pairs=exact_pairs(t,aux,mode,3.)
    if not len(pairs):return out
    assert len(np.unique(pairs))==pairs.size
    for k,ref,channel in comparisons:
        p=profiles[k][pairs];m=profiles[ref][pairs]
        donor=m+(p-m)[:,::-1]
        free=[1,3,4,5,7]
        wrong=m.copy();wrong[:,:,free]=fastproj(donor[:,:,free],m[:,:,free].sum(-1))
        pres=y[pairs];left,right,radius=match_projected(m,p,wrong)
        for nm,z,u in [('equal_size',left,right),('as_observed',p,wrong)]:
            delta=((u-pres)**2-(z-pres)**2).mean(1)
            size=np.linalg.norm(z-m,axis=2).mean(1)
            rel=np.linalg.norm(z-u,axis=2).mean(1)
            for j,l in enumerate(pairs):
                out.append(dict(stage=tag,repeat=rep,fold=seq,block=t[l[0]],i=ids[l[0]],j=ids[l[1]],
                      feature=channel,arm=k,base=ref,comparison=nm,avg_mse_gain=delta[j].mean(),
                      gains_i=delta[j,0],gains_f=delta[j,3],gains_c=delta[j,6],
                      radius=size[j],contrast=rel[j]))
    return out
def run():
    d,tr,cv,*_=fixed_data();o=target_data()
    a=load('dev');b=load('cn')
    results=[];deltas=[];ci=[];perm=[]
    def one(name,folds,mode):
        m=len(o.labels);seen=np.bincount(np.concatenate([q for _,q in folds]),minlength=m);use=seen>0
        acc={};err={}
        for j,(ref,te) in enumerate(folds):
            assert not np.intersect1d(ref,te).size
            h,t=augment(ref,te,mode)
            f=NS(tr=tr,te=te,y=d.Y,cv=cv,pred=cv.sum(1),u=t)
            q=estimates(fit(f,a,b,ref))
            base=reconstruct(o,h,mode,te,ref,t)
            bank=allocate(base,.25*q['sham'][1,:,1],o.labels[ref],projected_reference(o,ref,mode))
            if not name.startswith('repeat'):
                perm.extend(stage_pairs8(name,0,j,te,o.labels[te],t,o.group[te],bank,[(k,'kept',k) for k in bank if k!='kept']))
            for k,x in bank.items():
                acc.setdefault(k,np.zeros((m,8)))[te]+=x
                e=x-o.labels[te];err.setdefault(k,np.zeros((m,16)))[te]+=np.c_[e*e,abs(e)]
        y=o.labels[use];n=len(y)
        p={k:x[use]/seen[use,None] for k,x in acc.items()}
        h={k:x[use]/seen[use,None] for k,x in err.items()}
        old=p['kept'];c0=macro_ccc(y,old[None]);v=h['kept']
        np.testing.assert_allclose(h['uniform'][:,:8].mean(),row(545,stage=name,arm='bg_four').MSE,atol=1.e-8,rtol=0)
        rng=np.random.default_rng(268099)
        if not name.startswith('repeat'):w=rng.multinomial(n,np.ones(n)/n,9999)/n
        for k,x in h.items():
            dif=v-x;u=p[k];c=macro_ccc(y,u[None]);s=dif.mean(0)
            rec=dict(stage=name,n=n,arm=k,F_mse=x[:,3].mean(),three_mse=x[:,SUB].mean(),MSE=x[:,:8].mean(),
                  MAE=x[:,8:].mean(),ccc=c,F=s[3],F_mae=s[11],I=s[0],A=s[6],other=s[R4].mean(),three=s[SUB].mean(),
                  three_mae=s[np.array(SUB)+8].mean(),all8=s[:8].mean(),mae_gain=s[8:].mean(),ccc_gain=c-c0,
                  sum_max=np.abs(u.sum(1)-old.sum(1)).max(),changed=(abs(u[:,3]-old[:,3])>EPS).sum())
            rec['passes']=int(rec['F']>EPS and min(rec[j] for j in ('three','three_mae','all8','mae_gain','ccc_gain'))>=-EPS)
            results.append(rec)
            for j in range(8):
                deltas.append(dict(stage=name,n=n,arm=k,item=j+1,mse_gain=s[j],mae_gain=s[j+8],ccc_gain=cc(y[:,j],u[:,j])-cc(y[:,j],old[:,j])))
            if not name.startswith('repeat'):
                def bootccc(Y,X):
                    return (2*(w@(X*Y)-(w@X)*(w@Y))/(w@(Y**2+X**2)-2*(w@X)*(w@Y)).clip(1e-8)).mean(1)
                for ref0 in ['kept','uniform','reverse']:
                    df=h[ref0]-x
                    for col,j in [('F',[3]),('three',SUB),('all8',list(range(8))),('other',R4),('mae_gain',list(range(8,16))),('ccc_gain',None)]:
                        if j is None:
                            gain=c-macro_ccc(y,p[ref0][None])
                            samples=bootccc(y,u)-bootccc(y,p[ref0])
                        else:
                            q=df[:,j].mean(1);gain=q.mean();samples=w@q
                        l,r0=np.quantile(samples,[.025,.975])
                        ci.append(dict(stage=name,n=n,arm=k,ref=ref0,metric=col,gain=gain,lo=l,hi=r0))
    for key in ['provided_clean','TAV43','T43','T33']:one(key,*groups_for(key))
    codes=o.group.astype(int)+2*(np.arange(76)>=43)
    for i in range(23,43):
        f=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=i).split(np.arange(76),codes))
        one('repeat_'+str(i),f,'T')
    for i,(lst,name) in enumerate(zip([results,deltas,ci,sum_swaps(perm)],['中文按训练组误差分配四项的代价','中文误差分配的逐条目变化','中文误差分配与均分反序的配对区间','中文误差分配固定总分互换']),548):
        save(lst,'表'+str(i)+'_'+name)
    print(pd.DataFrame(results).query('stage=="provided_clean"')[['arm','F','other','all8','mae_gain','ccc_gain','passes']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
