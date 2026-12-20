"""Exploratory local calibration with two item contrasts. Never fits coefficients on assessment records."""
from questions23 import *
@lru_cache(1)
def background():return ready()
def zscore(v,rows,w,avail=None):
    if avail is None:avail=np.ones(v.shape[1:])
    weight=w[:, :,None]*avail[rows][None]
    weight=weight/weight.sum(1,keepdims=True).clip(1.e-9)
    mu=(weight*v[:,rows]).sum(1)
    sd=np.sqrt((weight*(v[:,rows]-mu[:,None])**2).sum(1)).clip(.01)
    return np.clip((v-mu[:,None])/sd[:,None],-2.5,2.5)*avail[None]
def make_views(ref,w,speech,topic='direction'):
    H=background()
    v=zscore(speech[:,:,None],ref,w)
    x=H.tgt[topic]
    content=zscore(np.broadcast_to(x,(len(w),*x.shape)),ref,w,H.valid)
    c=zscore(content@U,ref,w)
    return np.concatenate((v,c),-1)
def residual_cov(x,ref,yr,w,method):
    assert len(yr)==len(ref)
    r=len(w);n=len(ref)
    g=yr.sum(1)
    t=(g-8)/6.
    if method=='unconditional':B=np.ones((n,1))
    elif method=='linear':B=np.stack([np.ones(n),t],1)
    elif method=='exact':B=np.eye(25)[g.astype(int)]
    else:B=np.stack([np.ones(n),t,t**2],1)
    Y=yr[:,FOCUS]@U
    A=B.T[None]*w[:,None]
    D=np.concatenate([x[:,ref],np.broadcast_to(Y,(r,*Y.shape))],axis=2)
    result=D-B[None]@(np.linalg.pinv(A@B)@A@D)
    return result[:,:,:-2],result[:,:,-2:]
def fitted(x,te,ref,yr,w,design,method='quadratic'):
    u,y=residual_cov(x,ref,yr,w,method)
    t=np.zeros((len(w),len(te),2))
    for j,coords in enumerate(design):
        if not len(coords):continue
        a=u[:,:,coords];z=x[:,te][:,:,coords]
        B=a.transpose(0,2,1)*w[:,None,:]
        d=len(coords)
        coef=np.linalg.solve(B@a+d*np.eye(d),B@y[:,:,j:j+1])
        t[:,:,j]=(z@coef).squeeze(2)
    return t@U.T
def latent(m,x,te,ref,y,w,complete=False):
    # y is only the reference group's label matrix.
    assert not np.intersect1d(te,ref).size and len(y)==len(ref)
    e=pair(m,np.zeros(m.shape[:-1]))
    opt=dict(axes=([(0,1),(2,)],'quadratic'),joint=([(0,1,2)]*2,'quadratic'),
       no_condition=([(0,1),(2,)],'unconditional'),no_voice=([(1,),(2,)],'quadratic'),
       no_topics=([(0,),()],'quadratic'),no_gap=([(),(2,)],'quadratic'),
       no_attention=([(0,1),()],'quadratic'),single_each=([(0,),(2,)],'quadratic'))
    if complete:
        opt.update(linear=([(0,1),(2,)],'linear'),exact=([(0,1),(2,)],'exact'),joint_raw=([(0,1,2)]*2,'unconditional'))
    bank={'neutral':e,'english':m,'uniform':np.tile(e.mean(-1,keepdims=True),(1,1,3))}
    for k,(idx,kind) in opt.items():
        step=fitted(x,te,ref,y,w,idx,kind)
        bank[k]=project(step,e)
        if k=='axes':
            bank['wrong_axis']=project(step@U[:,::-1]@U.T,e)
            bank['reversed']=project(-step,e)
    return bank
def evaluate(tag,all_controls=True):
    d=cn_group(tag);ref=d.ref;te=d.te;w=np.ones((1,len(ref)))/len(ref)
    tg=target_data()
    y=tg.labels[ref]
    speech=transfer_score(tg.x['low'],ref,w,english_axis())
    x=make_views(ref,w,speech)
    bank=latent(d.m[None],x,te,ref,y,w,True)
    if all_controls:
        for key in ('signed','pooled','direction_retrieval','uncentered',*['shift'+str(i) for i in range(1,12)]):
            xx=make_views(ref,w,speech,key)
            z=latent(d.m[None],xx,te,ref,y,w,False)
            bank[key]=z['axes']
        for k in ['calibrated','local_mean','local_score','local_increment','local_speech','local_text']:
            with np.load(C/f'local_{tag}.npz') as a:bank[k]=a[k][None]
        with np.load(C/f'adapt_{tag}.npz') as a:
            for k in ['direction','bounded']:bank['audio_'+k]=a[k][None]
    np.savez_compressed(C/f'axes_{tag}.npz',**{k:v[0] for k,v in bank.items()})
    tab=summary(NS(Y=d.y,template=bank['neutral'],stage=tag,n=len(te),reps=1),bank)
    tab['gain_vs_english']=tab.gain-tab.loc[tab.arm=='english','gain'].iloc[0]
    tab['gain_vs_full_equal']=tab.gain-tab.loc[tab.arm=='uniform','gain'].iloc[0]
    tab['ref_n']=len(ref)
    return tab
if __name__=='__main__':
    with threadpool_limits(1):
        res=[]
        for tag in ('TAV43','T43','T33'):
            tab=evaluate(tag);res.append(tab)
            if tag!='T43':
                print(tag,tab.iloc[:15,[1,4,6,7,8,10,12,14,16]].round(5).to_string(index=False))
                print('wins vs shifts',sum(tab.query("arm.str.startswith('shift')",engine='python').gain<tab.query("arm=='axes'").gain.iloc[0]))
        save(pd.concat(res,ignore_index=True),'表337_CMDC按两个分差校准的互换验证和消融')

