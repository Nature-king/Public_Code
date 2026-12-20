"""Frozen Chinese local calibration and increment-only comparison. No official English score used."""
from combined26 import *
from transfer24 import augment,fixed_data,target_data,groups_for,StratifiedKFold
def run():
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
            active=q['matched'][1,:,1];off=q['sham'][1,:,1]
            p=h['half']
            models=dict(kept=p,template=h['neutral'],add=move(p,.25*active),reverse=move(p,-.25*active),
                    speech=move(p,.25*q['delivery'][1,:,1]),text=move(p,.25*q['meaning'][1,:,1]),control=move(p,.25*off))
            if not name.startswith('repeat'):
                test.extend(stage_pairs(name,0,j,te,o.labels[te],t,o.group[te],models,[
                    ('kept','template','previous'),('add','kept','added'),('add','template','all'),('control','kept','control')]))
            for k,z in models.items():
                np.testing.assert_allclose(z.sum(1),p.sum(1),atol=1.e-8)
                err=o.labels[te][:,SUB]-z
                acc.setdefault(k,np.zeros((m,6)))[te]+=np.c_[err**2,abs(err)]
        use=seen>0
        h={k:val[use]/seen[use,None] for k,val in acc.items()}
        bench=row(443,stage=name,arm='kept24')
        np.testing.assert_allclose(h['kept'][:,:3].mean(),bench.mse,rtol=0,atol=1.e-8)
        for k,x in h.items():
            s=h['template']-x;v=h['kept']-x
            gain=(v[:,1].sum()-v[:,1])/(len(x)-1)
            summary.append(dict(stage=name,arm=k,overlap=0,n=len(x),mse=x[:,:3].mean(),mae=x[:,3:].mean(),
               I=s[:,0].mean(),F=s[:,1].mean(),A=s[:,2].mean(),F_mae=s[:,4].mean(),three=s[:,:3].mean(),
               vs24_F=v[:,1].mean(),vs24_mae=v[:,3:].mean(),vs24_three=v[:,:3].mean(),loo_vs24_F=gain.min()))
    for key in ['TAV43','T43','T33','provided_clean']:one(key,*groups_for(key))
    codes=o.group.astype(int)+2*(np.arange(76)>=43)
    for i in range(23,43):
        f=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=i).split(np.arange(76),codes))
        one('repeat_'+str(i),f,'T')
    x=pd.DataFrame(summary)
    save(x,'表498_中文保留分支和同人回答对照的固定小计转移')
    save(sum_swaps(test),'表499_中文同组同分的新增回答证据互换')
    print(x.query('stage=="provided_clean"').iloc[:,[1,4,5,7,11,12,13]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
