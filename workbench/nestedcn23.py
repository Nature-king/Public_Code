"""Chinese calibration nested within the outer reference group. No access to any outer labels for selection."""
from hybrid23 import *
from specific23 import regress
from sklearn.model_selection import KFold
CORE=['neutral','axes','exact','specific','denial','complete','hybrid','all_three']
def pool(ref,te,mode):
    assert not np.intersect1d(ref,te).size
    w=np.full((1,len(ref)),1./len(ref));d=target_data()
    m,t=template_cn(mode,te,ref,w)
    speech=transfer_score(d.x['low'],ref,w,english_axis())
    x=make_views(ref,w,speech);e=pair(m,np.zeros(m.shape[:2]))
    tr=d.labels[ref]
    z={'neutral':e,'specific':project(regress(x,te,ref,tr,w,[(0,),(1,),(2,)]),e)}
    for name,kind in [('exact','exact'),('axes','quadratic')]:
        z[name]=project(fitted(x,te,ref,tr,w,[(0,1),(2,)],kind),e)
    features,valid=offset_controls()
    a,c=projected(features['denial'],valid['denial'],ref,te,w,e)
    z.update(denial=a,complete=c,hybrid=gap(z['exact'],a),all_three=.5*(z['exact']+c))
    for j in range(1,12):
        tag=f'shift{j}';_,y=projected(features[tag],valid[tag],ref,te,w,e)
        z[tag]=.5*(z['exact']+y)
    assert set(z)==set(CORE)|{f'shift{j}' for j in range(1,12)}
    for k,v in z.items():
        assert np.isfinite(v).all() and v.min()>=-1e-8 and v.max()<=3+1e-8
        np.testing.assert_allclose(v.sum(-1),m.sum(-1),atol=1.e-9,rtol=0)
    return {k:v[0] for k,v in z.items()}
def decide(ref,mode):
    y=target_data().labels[ref][:,FOCUS];reg={}
    # Use a common text backbone within all reference groups, including the two reciprocal splits.
    model='T'
    for tr,va in KFold(5,shuffle=True,random_state=230).split(ref):
        bank=pool(ref[tr],ref[va],model)
        for k,p in bank.items():reg.setdefault(k,np.full_like(y,np.nan))[va]=p
    assert all(np.isfinite(x).all() for x in reg.values())
    base=reg['neutral']-y
    results={}
    for k,z in reg.items():
        err=z-y
        results[k]=stats(base*base-err*err,abs(base)-abs(err)).mean(0)
    def pick(keys,idx):
        keep=[k for k in keys if results[k][idx].min()>1.e-9]
        return max(keep,key=lambda k:results[k][0]) if keep else 'neutral'
    return dict(reselect=pick(CORE,[0,2,3,5]),all_positive=pick(CORE,[0,2,3,4,5]),mse_only=pick(CORE,[0]),with_shifts=pick(reg,[0,2,3,5]))
def review(folds,mod,tag):
    y=target_data().labels[:,FOCUS]
    times=np.bincount(np.concatenate([te for _,te in folds]),minlength=len(y))
    n=(times>0).sum();reg={};rows=[]
    for j,(tr,te) in enumerate(folds):
        assert not np.intersect1d(tr,te).size
        keep=decide(tr,mod)
        h=pool(tr,te,mod)
        for name,sel in keep.items():
            rows.append(dict(stage=tag,fold=j+1,rule=name,train=len(tr),test=len(te),overlap=0,selected=sel))
            h[name]=h[sel]
        e=h['neutral']-y[te]
        for k in [*CORE,*keep.keys()]:
            z=h[k]-y[te]
            g=stats(e*e-z*z,abs(e)-abs(z))
            reg.setdefault(k,np.zeros(6))[:]+=(g/times[te,None]).sum(0)/n
    return rows,[dict(stage=tag,n=n,arm=k,**dict(zip(['gain','pair_gain','interest','fatigue','attention','mae_gain'],val))) for k,val in reg.items()]
def main():
    logs=[];values=[]
    for tag in ('TAV43','T43','T33','provided_clean'):
        splits,mode=groups_for(tag);a,b=review(splits,mode,tag);logs+=a;values+=b
    d=target_data();mask=d.group.astype(int)+2*(np.arange(76)>=43)
    for seed in range(23,43):
        splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.arange(76),mask))
        a,b=review(splits,'T',f'repeat_{seed}');logs+=a;values+=b
        if seed%5==2:print(seed,flush=True)
    tab=pd.DataFrame(values)
    control=pd.concat([pd.read_csv(next(O.glob(f'表{num}_*'))) for num in [368,369]])
    g=tab.query("arm in ['exact','all_three','hybrid','denial']").merge(control,on=['stage','arm'],how='left')
    np.testing.assert_allclose(g.gain_x,g.gain_y,atol=1.e-8,rtol=0)
    save(logs,'表376_中文校准每次只从训练样本中选型的记录')
    save(tab,'表377_中文校准训练折内选型后的留出表现')
    print(tab.query("stage=='provided_clean'").tail(4).round(6).to_string(index=False))
    print(tab[tab.stage.str.startswith('repeat')].query("arm=='reselect'").iloc[:,3:].agg(['mean',lambda x:sum(x>1.e-9)]).round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):main()
