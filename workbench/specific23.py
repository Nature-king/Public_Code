"""Modality ablations and calibration-label sensitivity. No change to the official model."""
from crossfit23 import *
from axesrisk23 import stats
def regress(x,te,ref,yr,w,design):
    r,t=residual_cov(x,ref,yr,w,'exact')
    z=t@U.T
    out=np.zeros((len(w),len(te),3))
    for j,sub in enumerate(design):
        a=r[:,:,sub];h=x[:,te][:,:,sub]
        B=a.transpose(0,2,1)*w[:,None,:]
        coef=np.linalg.solve(B@a+len(sub)*np.eye(len(sub)),B@z[:,:,j:j+1])
        out[:,:,j]=(h@coef).squeeze(2)
    return out-out.mean(-1,keepdims=True)
def models(te,ref,tag,w,all_models):
    d=target_data();y=d.labels[ref]
    assert not np.intersect1d(te,ref).size
    wu=np.full((1,len(ref)),1./len(ref))
    # All unlabelled reference interviews stay available. Only their labels are subsampled.
    s=transfer_score(d.x['low'],ref,wu,english_axis())
    m=template_cn(tag,te,ref,wu)[0];e=pair(m,np.zeros(m.shape[:2]))
    m=np.broadcast_to(e,(len(w),len(te),3))
    x=make_views(ref,wu,s)
    def stretch(v):return np.broadcast_to(v,(len(w),*v.shape[1:]))
    h=stretch(x)
    exact=fitted(h,te,ref,y,w,[(0,1),(2,)],'exact')
    z={'neutral':m,'exact':project(exact,m)}
    if all_models:
        by_item=regress(h,te,ref,y,w,[(0,),(1,),(2,)])
        content=zscore(np.broadcast_to(background().tgt['direction'],(1,76,3)),ref,wu,background().valid)
        z.update(specific=project(by_item,m),swapped=project(regress(h,te,ref,y,w,[(1,),(0,),(2,)]),m),
            shared=project(regress(h,te,ref,y,w,[(0,1,2)]*3),m),mix=project((exact+by_item)*.5,m),
            own_text=project(regress(stretch(content),te,ref,y,w,[(0,),(1,),(2,)]),m),
            own_voice_text=project(regress(stretch(np.concatenate((x[:,:,:1],content),2)),te,ref,y,w,[(0,),(2,),(3,)]),m))
    for k,v in z.items():
        assert np.isfinite(v).all() and v.max()<=3+1e-8 and v.min()>=-1.e-8
        np.testing.assert_allclose(v.sum(2),m.sum(2),rtol=0,atol=1.e-8)
    return z
def groups_for(target):
    if target=='provided_clean':return available()[0],'T'
    d=cn_group(target);return [(d.ref,d.te)],target
def analysis(tag,budget=0,seed=230963):
    rng=np.random.default_rng(seed);split,mode=groups_for(tag)
    n=76 if mode=='T' else len(split[0][1]);counts=np.bincount(np.concatenate([te for ref,te in split]),minlength=76)
    gains={};info=[]
    for ref,te in split:
        y=target_data().labels[te][:,FOCUS];t=target_data().labels[ref].sum(1).astype(int)
        if not budget:
            w=np.full((1,len(ref)),1./len(ref))
        else:
            w=np.zeros((500,len(ref)));ix=np.argsort(rng.random(w.shape),axis=1)[:,:budget]
            np.put_along_axis(w,ix,1./budget,axis=1)
        info.append(((w>0).astype(float)@np.eye(25)[t]>=2).sum(1))
        wtest=(1./counts[te])/n
        for j in range(0,len(w),100):
            h=w[j:j+100];z=models(te,ref,mode,h,not budget);e=z['neutral']-y
            if not budget:
                un=one(te,ref,mode,False)[0]
                np.testing.assert_allclose(z['exact'][0],un['exact'],atol=1.e-9,rtol=0)
            for k,v in z.items():
                err=v-y;g=stats(e**2-err**2,abs(e)-abs(err))
                gains.setdefault(k,np.zeros((len(w),6)))[j:j+len(h)]+=np.sum(wtest[None,:,None]*g,axis=1)
    rows=[]
    for k,g in gains.items():
        values=dict(zip(['gain','pair_gain','interest','fatigue','attention','mae_gain'],g.mean(0)))
        rows.append(dict(stage=tag,n=n,arm=k,labels_per_ref=budget or 'all',draws=len(g),
         same_score_groups=np.mean(info),**values,positive_MSE=np.mean(g[:,0]>1.e-9),
         positive_MAE=np.mean(g[:,5]>1.e-9),both_symptoms=np.mean(np.min(g[:,2:4],axis=1)>1.e-9),
         all_symptoms=np.mean(np.min(g[:,2:5],axis=1)>1.e-9),p05=np.quantile(g[:,0],.05),p95=np.quantile(g[:,0],.95)))
    return rows
def main():
    table=[];sizes=[]
    for i,tag in enumerate(['TAV43','T43','T33','provided_clean']):
        rows=analysis(tag);table.extend(rows)
        for z in (8,16,24,32,48):
            if not tag=='provided_clean' and z>32:continue
            line=analysis(tag,z,230980+i*50+z)
            sizes.extend(r for r in line if r['arm']=='exact')
        sizes.extend(r for r in rows if r['arm']=='exact')
    save(table,'表360_中文症状分支对照与两项相对分差校准')
    save(sizes,'表361_保留无标签访谈时减少校准标签人数的敏感性')
    print(pd.DataFrame(table).query("stage!='T43'").iloc[:,[0,2,6,8,9,10,11]].round(6).to_string(index=False))
    print(pd.DataFrame(sizes).query("stage=='provided_clean'").iloc[:,[3,6,8,9,10,12,14]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):main()
