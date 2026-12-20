"""Two-stage multi-view prediction. Fit the part shared with background first and remove it from the local kernel."""
from replay27 import *
from symptom26 import residual_matrix,residual,nuisance,projfit
from scipy.linalg import solve
from types import SimpleNamespace as NS
def base_kernel(f,k,level,cn_ref=None):
    tr=channel('dev')[k][f.tr];te=channel(level)[k][f.te]
    mu=tr.mean(0);ref=mu if cn_ref is None else channel(level)[k][cn_ref].mean(0)
    sd=tr.std(0).clip(1e-5)
    tr,te=((x-m)/sd for x,m in [(tr,mu),(te,ref)])
    tr,te=residual(tr.clip(-4,4),nuisance(f.tr,f.y,'basic'),te.clip(-4,4))
    tr,te=projfit(tr,te,f.pred,f.u)
    a=np.vstack([tr,te]);K=a@tr.T
    return K/np.diag(K).mean().clip(1.e-8)
def components(f,level,cn_ref=None):
    y=f.y;n=len(y);m=len(f.te)
    assert len(f.tr)==len(y)==len(f.cv)
    if cn_ref is None:assert not np.intersect1d(f.tr,f.te).size
    else:assert not np.intersect1d(cn_ref,f.te).size
    K={k:base_kernel(f,k,level,cn_ref) for k in channel(level) if k!='audit'}
    mean=lambda keys:np.mean([K[k] for k in keys],0)
    global0=mean(['reference','tone','variation'])
    neutral=K['reference'];matched=K['paired']
    local=mean(['target','target_emo','target_signed','target_words'])
    control=mean(['placebo','placebo_emo','placebo_signed','placebo_words'])
    voiced=mean(['target','target_emo']);signed=mean(['target_signed','target_words'])
    differential=mean(['difference','stance'])
    T0=residual_matrix(y,'t');T1=residual_matrix(y,'ts')
    # Use participant-specific deviations from training totals. Split sample degrees of freedom supported by each contrast.
    goals=np.stack([y[:,3],y[:,3]-.5*y[:,SUB].mean(1),y[:,3]-f.cv[:,3],y.sum(1)-f.pred],1)
    out={}
    def residualize(G,L):
        # R = I - G (G + lambda I)^-1 on the training set. Project both sides with the corresponding estimator outside training.
        H=solve(G[:n]+4*np.eye(n),G.T,assume_a='pos').T
        tmp=L-H@L[:n];res=tmp-tmp@H[:n].T
        return res/np.diag(res).mean().clip(1.e-8)
    def solve_effect(g,D,a,reg=16):
        left=D@g[:n]@D.T;coef=solve(left+reg*np.eye(n),D@a,assume_a='pos')
        return g@(D.T@coef)
    def main(G,D=T1):return solve_effect(G,D,goals)
    for k,g in [('reference',neutral),('background',global0),('paired',matched),('active',local),('fake',control),('spoken',voiced),('meaning',signed),('contrast',differential),('target',K['absolute'])]:
        out[k]=main(g)[n:]
    # Hold the global component fixed. Local cues are trained on the remaining target residual.
    for h,G,D in [('base',global0,T1),('plain',neutral,T1),('smooth',global0,.5*(T0+T1))]:
        bg=main(G,D);out[h]=bg[n:]
        for k,L in [('activity',local),('foil',control),('voice',voiced),('text',signed),('diff',differential)]:
            rel=residualize(G,L)
            out[h+'_'+k]=solve_effect(rel,D,goals-bg[:n])[n:]
    # Separately model an increment to total error; unlike the fatigue objective it may depend on severity.
    c=np.eye(n)-np.ones((n,n))/n
    bg=solve_effect(global0,c,goals);ex=solve_effect(residualize(global0,local),c,goals-bg[:n])
    out['total_base']=bg[n:];out['total_local']=ex[n:]
    aux=channel(level)['audit'][f.te];out['info']=aux
    return out
def variants(h):
    def sel(k,j=1):return h[k][...,j]
    common=sel('base');signal=sel('base_activity');ref=sel('reference')
    res={'reference':ref,'global':common,'paired':sel('paired'),'raw_local':sel('active'),'equal':.5*(common+sel('active'))}
    for tag in ['base','plain','smooth']:
        a=sel(tag);b=sel(tag+'_activity')
        for key,l in [('residual',b),('foil',sel(tag+'_foil')),('voice',sel(tag+'_voice')),('text',sel(tag+'_text')),('diff',sel(tag+'_diff')),('flip',-b)]:
            res[tag+'_'+key]=a+l
    c=sel('base_voice');v=sel('base_text');info=h['info']
    reliability=np.minimum(1.,info[...,4]/4.)*np.sqrt(info[...,6].clip(0.,1.))
    res.update(agreement=common+signal*(c*v>0.),weighted=common+signal*reliability,
        local_only=signal,voice_only=c,meaning_only=v,balanced=.5*(common+signal),
        predicted_error=sel('base',2)+sel('base_activity',2),item=sel('base',0)+sel('base_activity',0))
    return {k:.25*v for k,v in res.items()}
def devsignals(name):
    d,z=raw(name);p=X/f'voice_{name}.npz'
    if p.exists():
        with np.load(p) as h:return dict(h)
    b=stack_output(d,lambda f:components(f,'dev'))
    np.savez_compressed(p,**b)
    return b
def officialsignals():
    p=X/'voice_apply.npz'
    if p.exists():
        with np.load(p) as h:return dict(h)
    d,z=raw('extra');v=devsignals('extra');rows=[]
    for i,f in enumerate(d.folds):
        test=np.r_[f.te,np.arange(218,274)]
        with np.load(X/f'base{i}.npz') as a:u=a['u']
        x=components(NS(**{**vars(f),'u':u,'te':test}),'full')
        for k,arr in x.items():np.testing.assert_allclose(arr[:len(f.te)],v[k][f.rep,f.row],rtol=0,atol=1.e-7,err_msg=k)
        rows.append({k:a[len(f.te):] for k,a in x.items()})
    b={k:np.stack([u[k] for u in rows]) for k in rows[0]}
    np.savez_compressed(p,**b)
    return b
def run():
    for name in ('original','interview','extra'):
        v=devsignals(name);print(name,v['base'].shape,flush=True)
    print(officialsignals()['base'].shape)
if __name__=='__main__':
    with threadpool_limits(1):run()
