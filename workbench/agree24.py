"""Sensitivity of the direct interview regression to the training control set.
Three scorings remove: full sum; sum and sleep; the six other items.
Confirm if signs agree. This is new post-retrospective work, no official predictions.
"""
from specific24 import *
from transfer24 import pool,cnbase,target_data,groups_for,StratifiedKFold
from swap23 import stage_pairs
def direct(b):
    p=b['balance'];out=dict(baseline=p)
    for k in ('language','joint'):
        xs=np.stack([b[j+'_'+k]-p for j in ('t','ts','other')])
        lo=xs.min(0);hi=xs.max(0)
        h=np.where(lo>0,lo,np.where(hi<0,hi,0.))
        def center(y):return fastproj(y,p.sum(-1))
        out[k]=center(p+h);out[k+'_reverse']=center(p-h)
        out[k+'_mean']=p+xs.mean(0)
    return out
def evaluate():
    records=[];sw=[];stats=[]
    for tag in DEV:
        d=data(tag)
        with np.load(R/f'specific_{tag}.npz') as z:b=direct(z)
        records.append(metrics24(d,b))
        a=dict(template=d.template,model=b['language'],no_resid=b['baseline'],reverse=b['language_reverse'],
               average=b['language_mean'],joint=b['joint'])
        stats.extend(individual(d,a))
        for f in d.folds:
            z={k:x[f.rep,f.row] for k,x in a.items()}
            sw.extend(stage_pairs(tag,f.rep,f.num,f.te,d.y[f.te],f.s,d.pid[f.te]>=600,z,
                    [('model','template','full'),('model','no_resid','direct'),('joint','no_resid','joint')]))
    tab=pd.concat(records)
    save(tab,'表415_三种训练分组方向一致时才采用疲劳证据')
    save(stats,'表416_多种分组方向一致的个人证据重采样')
    save(sum_swaps(sw),'表417_一致方向的同分交换')
    print(tab.query("arm=='language'").iloc[:,[0,1,5,6,7,8,9,12,13]].round(5).to_string(index=False))
def cnproc():
    out=[]
    d,tr,cv,v,x,t,z=fixed_data();target=target_data()
    def subfold(folds,tag,mode):
        truth=target.labels[:,FOCUS]
        seen=np.bincount(np.concatenate([te for _,te in folds]),minlength=len(truth))
        n=(seen>0).sum();vals={}
        for ref,te in folds:
            assert not np.intersect1d(ref,te).size
            m=pool(ref,te,mode);c=m['all_three'];null=m['neutral']
            typ='TAV' if mode=='TAV43' else 'T'
            pred,u=cnbase(target.d,target.model,typ,te,ref,np.full((1,len(ref)),1/len(ref)))
            f=NS(y=d.y,cv=cv,pred=cv.sum(1),u=u[0],q=pred['original'][0],tr=tr,te=te,m=null,prior=c,last=c,ref=pred['personal'][0])
            fit=sleepfree(f,v,x,t,z,ref)
            a=direct(fit)
            a['ts_joint']=fit['ts_joint']
            diff={k:fastproj(c+p-a['baseline'],c.sum(-1)) for k,p in a.items()}
            for k,p in diff.items():
                y=truth[te];gain=(null-y)**2-(p-y)**2;g=abs(null-y)-abs(p-y)
                vals.setdefault(k,np.zeros(6))[:]+=(np.c_[gain,g]/seen[te,None]).sum(0)/n
        for k,g in vals.items():
            r=g-vals['baseline']
            out.append(dict(stage=tag,arm=k,n=n,three=g[:3].mean(),mae=g[3:].mean(),I=g[0],F=g[1],A=g[2],F_mae=g[4],vs23_F=r[1],vs23_Fmae=r[4],vs23_3=r[:3].mean()))
    for tag in ['TAV43','T43','T33','provided_clean']:
        groups,mode=groups_for(tag)
        subfold(groups,tag,mode)
    for seed in range(23,43):
        mask=target.group.astype(int)+2*(np.arange(76)>=43)
        groups=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.arange(76),mask))
        subfold(groups,'repeat_'+str(seed),'T')
    tab=pd.DataFrame(out)
    old=pd.read_csv(next(O.glob('表394_*'))).query("arm=='all_three'")
    np.testing.assert_allclose(tab.query("arm=='baseline'").three,old.three,atol=1.e-8)
    save(tab,'表418_中文校准上同睡眠及多分组方向复核')
if __name__=='__main__':
    with threadpool_limits(1):evaluate();cnproc()
