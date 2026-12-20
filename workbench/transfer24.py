"""Neither the source-only sleep slope nor its held-out centred inputs see held-out responses.
CMDC's prior local calibration uses other participants' labels. A shared frozen
English residual module on it is a transfer of the increment, not of the full system.
"""
from profile24 import *
from nestedcn23 import pool,groups_for,target_data,StratifiedKFold
from orient23 import cnbase
from profile19_ablation import inner_items
from swap23 import stage_pairs,summarize
@lru_cache(None)
def fixed_data():
    d=data('original')
    tr=np.arange(218);cv=inner_items()
    v=pool_features('dev');x=blocks24(v)
    t=pool_features('cn');z=blocks24(t)
    return d,tr,cv,v,x,t,z
def augment(ref,te,mode):
    assert not np.intersect1d(ref,te).size
    target=target_data();d,tr,cv,v,x,t,z=fixed_data()
    m=pool(ref,te,mode);c=m['all_three'];null=m['neutral']
    n='TAV' if mode=='TAV43' else 'T'
    pred,u=cnbase(target.d,target.model,n,te,ref,np.full((1,len(ref)),1/len(ref)))
    f=NS(y=d.y,cv=cv,pred=cv.sum(1),u=u[0],q=pred['original'][0],tr=tr,te=te,m=null,prior=c,last=c,ref=pred['personal'][0])
    # Make a fixed change to the Chinese allocation. No extra acoustic contrast for I/F here.
    w=basis(f);s=.5*step(w)
    def delta(j,axis):
        return x_axis(channel(f,w,x[j],z[j],ref),axis)
    content=delta('all_content','f');direc=delta('all_stance','f');voice=delta('low','f')
    aux=.5*(delta('all_react','ia')+delta('F_earlysign','ia'))
    shift=(content+direc+voice)/3
    def add(h):
        return fastproj(c+h,c.sum(1))
    new=.5*(add(s+aux)+add(s+aux+shift))
    p=dict(neutral=null,exact=m['exact'],all_three=c,shared=new,sleep=add(s),
           no_sleep=.5*(add(aux)+add(aux+shift)),day=add(.5*shift),text=add(.25*(content+direc)),
           no_day=add(s+aux),reversed_sleep=add(-s))
    text=.25*(content+direc)
    p.update(half=.5*(p['text']+c),opposite=.5*(add(-text)+c),
         same_magnitude=.5*(add(-np.abs(text[:,1:2])*np.array([-.5,1.,-.5]))+c),
         content_only=add(.25*content),direction_only=add(.25*direc),
         mean_with_exact=.5*(p['text']+m['exact']))
    for a in p.values():np.testing.assert_allclose(a.sum(1),null.sum(1),atol=1.e-8,rtol=0)
    return p,f.u
def study(folds,mode,tag,sw=False):
    n=76;d=target_data();y=d.labels[:,FOCUS];tally=np.zeros(n,int)
    gains={};records=[]
    for i,(ref,te) in enumerate(folds):
        p,t=augment(ref,te,mode)
        if sw:
            records.extend(stage_pairs(tag,0,i,te,d.labels[te],t,d.group[te],p,[
                ('all_three','neutral','old'),('shared','neutral','new'),('shared','all_three','added'),('shared','no_day','day'),('half','all_three','text_increment'),('half','neutral','half')]))
        tally[te]+=1
        for k,z in p.items():
            a=y[te]-z
            gains.setdefault(k,np.zeros((n,6)))[te]+=np.c_[a*a,abs(a)]
    q=tally>0
    err={k:z[q]/tally[q,None] for k,z in gains.items()}
    out=[]
    rng=np.random.default_rng(240009)
    res=rng.integers(0,q.sum(),size=(4999 if sw else 50,q.sum()))
    for k,h in err.items():
        corr=err['neutral']-h;inc=err['all_three']-h
        lo,hi=ci(corr[res,1].mean(1)) if sw else [np.nan]*2
        a,b=ci(inc[res,1].mean(1)) if sw else [np.nan]*2
        mean=corr.mean(0)
        out.append(dict(stage=tag,arm=k,n=q.sum(),n_rows=tally.sum(),max_per_person=tally.max(),overlap=0,
                  F=mean[1],I=mean[0],A=mean[2],F_mae=mean[4],three=mean[:3].mean(),mae=mean[3:].mean(),
                  three_mse=h[:,:3].mean(),three_mae=h[:,3:].mean(),lo_F=lo,hi_F=hi,
                  vs23_F=inc[:,1].mean(),vs23_F_lo=a,vs23_F_hi=b,vs23_3=inc[:,:3].mean(),vs23_MAE=inc[:,3:].mean()))
    return out,records
def run():
    out=[];pairs=[]
    for tag in ['TAV43','T43','T33','provided_clean']:
        f,m=groups_for(tag);z,r=study(f,m,tag,True)
        out+=z;pairs+=r
    d=target_data();mask=d.group.astype(int)+2*(np.arange(76)>=43)
    for seed in range(23,43):
        f=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.arange(76),mask))
        out+=study(f,'T','repeat_'+str(seed))[0]
    tab=pd.DataFrame(out)
    old=pd.read_csv(next(O.glob('表377_*')))
    check=tab.query('arm=="all_three"').merge(old.query('arm=="all_three"'),on='stage')
    assert len(check)==24
    np.testing.assert_allclose(check.three,check.gain,atol=1e-8)
    np.testing.assert_allclose(check.F,check.fatigue,atol=1e-8)
    z=summarize(pairs)
    original=tab.loc[~tab.arm.isin(['half','opposite','same_magnitude','content_only','direction_only','mean_with_exact'])]
    initial=summarize([row for row in pairs if row['feature'] not in ('text_increment','half')])
    for base,table in [('表392_中文固定校准与英文疲劳增量迁移的逐折复核',original),('表393_中文同分同组互换的分支稳定性',initial)]:
        old=O/(base+'.csv')
        if old.exists():
            pd.testing.assert_frame_equal(table.reset_index(drop=True),pd.read_csv(old),check_dtype=False,check_exact=False,atol=1.e-8,rtol=1.e-8)
        else:save(table,base)
    save(tab,'表394_中文保留原校准并收缩文本分支的双向复核')
    save(pd.concat([initial,z.loc[z.feature.isin(['text_increment','half'])]],ignore_index=True),'表395_中文文本收缩与同分同组互换')
    print(tab.query('stage=="provided_clean"').iloc[:,[1,6,7,8,9,10,11,16]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
