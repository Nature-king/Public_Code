"""Study the within-person interest-versus-fatigue contrast on the development data.

A score subspace is removed from the training loss. The nuisance projection is
estimated with training covariances only. No age, sex, protocol or other labels
are passed to the held participants' acoustic model.
"""
from contrast23 import *
from affect23 import D
@lru_cache(None)
def meta():
    frame=pd.read_csv(D/'AVEC2019-EDAIC/labels/detailed_lables.csv').set_index('Participant')
    # Questionnaire data outside the development group are not read into the model.
    pid=dataset('original').pid;d=frame.loc[pid]
    assert len(pid)==218 and d.index.is_unique
    sex=d.gender.map({'male':-1.,'female':1.,'unknown':0.}).to_numpy()
    assert np.isfinite(sex).all()
    return NS(sex=sex,age=d.age.to_numpy(),mode=(pid>=600).astype(float),pcl=d.filter(regex='^PCL-C').to_numpy(float))
def standard(z):
    return (z-z.mean(0))/z.std(0).clip(1e-6)
def nuisance(tr,y,key='basic'):
    d=meta()
    m=np.column_stack([d.sex[tr],d.age[tr],d.mode[tr]])
    if key=='age_sex':return standard(m[:,:2])
    if key=='interview':return standard(m[:,2:])
    if key=='basic':return standard(m)
    if key=='severity':return standard(np.column_stack((m,y.sum(1))))
    if key=='rich':
        z=source_features()['disc'][tr]
        return standard(np.column_stack((m,y.sum(1),z[:,1],z[:,-2])))
    raise ValueError(key)
def residual(x,z,h=None):
    # Orthogonal complement of the training cross-covariance span.
    if z is None or not z.size:return x,h
    dirs=z.T@x
    B=np.linalg.svd(dirs,full_matrices=False)
    right=B.Vh[B.S>B.S.max()*1.e-8]
    def project(a):return a-(a@right.T)@right
    out=project(x)
    assert np.max(abs(z.T@out))<1.e-7
    return out,project(h) if h is not None else None
def xpart(x,name):
    x=x['low']
    if name=='both':return x
    return x[:,:1024] if name=='level' else x[:,1024:]
def gap_fits(v,t,tr,te,y,ref=None,choose=None):
    results={};configs=['plain','age_sex','interview','basic','severity','rich']
    for view in ('both','level','dispersion'):
        if choose is not None and view not in choose:continue
        a=xpart(v,view)[tr];b=xpart(t,view)[te];c=xpart(t,view)[ref] if ref is not None else None
        x,h=blocks(a,b,c,False)
        for key in configs:
            if choose is not None and key not in choose[view]:continue
            n=None if key=='plain' else nuisance(tr,y,key)
            z,p=residual(x,n,h)
            for mode in ('matched','ordinary'):
                if choose is not None and mode not in choose[view][key]:continue
                rr=contrast_matrix(y,mode)
                name=view+'_'+key+'_'+mode
                results[name]=fit_eye(z,p,y,rr,False,16.)
    return results
def pair(p,t):
    # Exact two-coordinate projection avoids pushing any error into concentration.
    # t denotes the requested I-F difference, not a total.
    q=p.copy()
    mid=p[...,:2].sum(-1)/2.
    lim=np.minimum(mid,3.-mid)
    a=np.clip(t*.5,-lim,lim)
    q[...,0]=mid+a;q[...,1]=mid-a
    np.testing.assert_allclose(p.sum(-1),q.sum(-1),atol=1e-8,rtol=0)
    np.testing.assert_array_equal(p[...,2],q[...,2])
    return q
def difference(p):return p[...,0]-p[...,1]
def updated(m,prior,a,r=.5):
    return pair(prior,difference(prior)*(1-r)+r*difference(m+a))
def confounds(data,deltas):
    y=data.Y;u=y.sum(1)
    d=meta();i=data.idx
    base=data.template;stats=[]
    for k,x in deltas.items():
        h=difference(x).mean(0);q=difference(y[:,FOCUS])-difference(base).mean(0)
        for name,w in [('all',np.ones_like(u,bool)),('younger',d.age[i]<40),('older',d.age[i]>=40),('female',d.sex[i]==1),
                      ('male',d.sex[i]==-1),('manual',d.mode[i]==0),('auto',d.mode[i]==1)]:
            if w.sum()<5:continue
            def cor(t):return np.corrcoef(h[w],t[w])[0,1] if np.std(t[w])>0 and np.std(h[w])>0 else np.nan
            stats.append(dict(group=data.stage,view=k,stratum=name,n=int(w.sum()),sex_cor=cor(d.sex[i]),age_cor=cor(d.age[i]),
               interview_cor=cor(d.mode[i]),obs_cor=cor(u),target_cor=cor(q),gap_gain_mean_pred=np.mean(q[w]**2-(q[w]-h[w])**2)/4,
               subject_sd=np.std(h[w])))
    return pd.DataFrame(stats)
def study():
    d=dataset('original');v=source_features()
    raw=stack_output(d,lambda f:gap_fits(v,v,f.tr,f.te,f.y))
    np.savez_compressed(C/'development_speech.npz',**raw)
    m=d.template;old=d.old[:,:,FOCUS]
    z={k+'__gap':updated(m,m,h,1.) for k,h in raw.items()}
    z.update({k+'__blend':updated(m,old,h) for k,h in raw.items()})
    z['prior22']=old
    tab=summary(d,z);q=confounds(d,raw)
    save(tab,'表319_兴趣与疲劳分差的分层训练和语音混杂控制')
    save(q,'表320_语音分差与访谈方式年龄性别相关性')
    tmp=q.query("stratum=='all'").merge(q.query("stratum=='auto'")[['view','gap_gain_mean_pred']],on='view',suffixes=('','_auto'))
    print(tmp.query("view.str.contains('matched')",engine='python').iloc[:,[1,4,5,6,7,8,9,11]].round(4).to_string(index=False))
    print(tab[tab.arm.str.endswith('__blend')].sort_values('IF_gain',ascending=False).iloc[:6,[1,4,6,7,8,9,10,12,16]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):study()

