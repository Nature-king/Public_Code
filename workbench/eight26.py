"""CMDC full-item accounting. Total and sleep fixed to the local reference pipeline throughout."""
from speech26 import *
from transfer24 import cnbase
from functools import lru_cache
def reconstruct(o,h,mode,te,ref,t):
    n='TAV' if mode=='TAV43' else 'T'
    p,u=cnbase(o.d,o.model,n,te,ref,np.full((1,len(ref)),1/len(ref)))
    np.testing.assert_allclose(t,u[0],atol=1.e-8,rtol=0)
    sleep=p['personal'][0,:,2]
    ix=[0,1,3,4,5,6,7]
    base=np.broadcast_to(o.model.main.first.template[ix],(len(te),7))
    full=np.zeros((len(te),8));full[:,2]=sleep
    full[:,ix]=fastproj(base,t-sleep)
    np.testing.assert_allclose(full[:,SUB].sum(1),h['half'].sum(1),atol=1.e-8,rtol=0)
    full[:,SUB]=h['half']
    checkitems(full,t)
    return full
def build(full,q):
    loc=q['matched'][1,:,1];bg=q['sham'][1,:,1]
    agreement=np.where(loc*bg>0,np.sign(bg)*np.minimum(abs(loc),abs(bg)),0.)
    s=full.sum(1)
    out={'kept':full}
    for name,b in [('bg',bg),('local',loc),('mean',.5*(loc+bg)),('consensus',agreement),('reverse_bg',-bg)]:
        delta=.25*b
        x=full.copy();x[:,SUB]=move(full[:,SUB],delta);out[name+'_two']=x
        for side,free in [('six',[0,1,4,5,6,7]),('four',[1,4,5,7])]:
            u=full.copy();room=full[:,free].sum(1)
            v=u[:,3];a=np.clip(delta,np.maximum(-v,room-3.*len(free)),np.minimum(3.-v,room))
            u[:,3]+=a;u[:,free]=fastproj(full[:,free],room-a)
            out[name+'_'+side]=u
    for k,x in out.items():
        checkitems(x,s)
        np.testing.assert_allclose(x[:,2],full[:,2],atol=1.e-9,rtol=0)
    return out
def run():
    d,tr,cv,*_=fixed_data();o=target_data()
    a=load('dev');b=load('cn')
    results=[];deltas=[];ci=[]
    def one(name,folds,mode):
        m=len(o.labels);seen=np.bincount(np.concatenate([q for _,q in folds]),minlength=m);use=seen>0
        acc={};err={}
        for j,(ref,te) in enumerate(folds):
            assert not np.intersect1d(ref,te).size
            h,t=augment(ref,te,mode)
            f=NS(tr=tr,te=te,y=d.Y,cv=cv,pred=cv.sum(1),u=t)
            q=estimates(fit(f,a,b,ref))
            base=reconstruct(o,h,mode,te,ref,t)
            for k,x in build(base,q).items():
                acc.setdefault(k,np.zeros((m,8)))[te]+=x
                e=x-o.labels[te];err.setdefault(k,np.zeros((m,16)))[te]+=np.c_[e*e,abs(e)]
        y=o.labels[use];ix=[1,4,5,7];n=len(y)
        p={k:x[use]/seen[use,None] for k,x in acc.items()}
        h={k:x[use]/seen[use,None] for k,x in err.items()}
        old=p['kept'];c0=macro_ccc(y,old[None]);v=h['kept']
        for k,lab in [('kept','kept'),('local_two','local'),('bg_two','bg'),('consensus_two','consensus'),('mean_two','mean')]:
            np.testing.assert_allclose(h[k][:,SUB].mean(),row(540,stage=name,arm=lab).mse,rtol=0,atol=1.e-8)
        rng=np.random.default_rng(268088)
        if not name.startswith('repeat'):w=rng.multinomial(n,np.ones(n)/n,9999)/n
        for k,x in h.items():
            dif=v-x;u=p[k];c=macro_ccc(y,u[None]);s=dif.mean(0)
            rec=dict(stage=name,n=n,arm=k,F_mse=x[:,3].mean(),three_mse=x[:,SUB].mean(),MSE=x[:,:8].mean(),
                  MAE=x[:,8:].mean(),ccc=c,F=s[3],F_mae=s[11],I=s[0],A=s[6],other=s[ix].mean(),three=s[SUB].mean(),
                  three_mae=s[np.array(SUB)+8].mean(),all8=s[:8].mean(),mae_gain=s[8:].mean(),ccc_gain=c-c0,
                  sum_max=np.abs(u.sum(1)-old.sum(1)).max(),sleep_max=np.abs(u[:,2]-old[:,2]).max())
            rec['passes']=int(rec['F']>EPS and min(rec[j] for j in ('three','three_mae','all8','mae_gain','ccc_gain'))>=-EPS)
            results.append(rec)
            for j in range(8):
                deltas.append(dict(stage=name,n=n,arm=k,item=j+1,mse_gain=s[j],mae_gain=s[j+8],ccc_gain=cc(y[:,j],u[:,j])-cc(y[:,j],old[:,j])))
            if not name.startswith('repeat'):
                for col,j in [('F',[3]),('three',SUB),('all8',list(range(8))),('other',ix),('mae_gain',list(range(8,16)))]:
                    q=dif[:,j].mean(1);l,r0=np.quantile(w@q,[.025,.975])
                    ci.append(dict(stage=name,n=n,arm=k,metric=col,gain=q.mean(),lo=l,hi=r0))
    for key in ['provided_clean','TAV43','T43','T33']:one(key,*groups_for(key))
    codes=o.group.astype(int)+2*(np.arange(76)>=43)
    for i in range(23,43):
        f=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=i).split(np.arange(76),codes))
        one('repeat_'+str(i),f,'T')
    for i,(lst,name) in enumerate(zip([results,deltas,ci],['中文固定总分和睡眠后分配给两项四项六项','中文固定总分的八项误差代价','中文重新分配的各项配对区间']),545):
        save(lst,'表'+str(i)+'_'+name)
    print(pd.DataFrame(results).query('stage=="provided_clean" and (arm.str.startswith("bg") or passes==1)',engine='python')[['arm','F','three','all8','mae_gain','ccc_gain','passes']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
