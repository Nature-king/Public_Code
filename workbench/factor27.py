"""Compare stable speaker tendency, a paired difference, and their contributions to a cross-fitted error."""
from experiment27 import *
def factors(h,b=None):
    def a(k,j=1):return .25*h[k][...,j]
    stable=a('reference')
    matched=a('paired')
    # Equal trust in long background and the context-matched reference, each purged of common nuisance directions.
    dual=(stable+matched)/2.
    local=a('plain_diff')
    residual=a('plain_diff',2)
    err=a('plain',2)
    mixerror=(local+residual)*.5
    mask=h['info'][...,4]/(h['info'][...,4]+2.)
    adj=((a('plain')+a('plain',2))*.5+(a('paired')+a('paired',2))*.5)*.5
    candidates=dict(stable=stable,paired=matched,dual=dual,zero=0*dual,local=local,
        pair_global=stable+local,pair_reverse=stable-local,dual_local=dual+local,dual_reverse=dual-local,
        residual=err,err_local=err+residual,err_reverse=err-residual,adaptive=adj+mask*mixerror,
        adaptive_reverse=adj-mask*mixerror,adaptive_base=adj,adaptive_full=adj+mixerror,adaptive_foil=adj+mask*.5*(a('plain_foil')+a('plain_foil',2)),
        adaptive_target=adj+mask*.5*(a('plain_activity')+a('plain_activity',2)),adaptive_local=mask*mixerror,
        equal=.5*(dual+local),agreement=dual+np.where(dual*local>0,local,0.),
        orthogonal=dual+a('base_diff'),matched_only=matched+local,shrink=dual+mask*local)
    if b is not None:
        reference=b['sham'][:,:,1]-b['no_resid'][:,:,1]
        old=b['model'][:,:,1]-b['no_resid'][:,:,1]
        candidates.update(legacy=reference,legacy_local=old,baseline_mean=.5*(reference+old),revised=reference+mask*mixerror,
                         increment=.5*(old+local),mixed=.5*(stable+reference)+mixerror)
    return candidates
TEST=[('pair_global','stable'),('dual_local','dual'),('matched_only','paired'),('err_local','residual'),
      ('adaptive','adaptive_base'),('adaptive_full','adaptive_base'),('adaptive_foil','adaptive_base'),
      ('adaptive_target','adaptive_base'),('equal','dual'),('agreement','dual'),('shrink','dual'),
      ('revised','legacy'),('baseline_mean','legacy')]
def english():
    rows=[];swaps=[]
    for stage in ('original','extra','interview'):
        d,b,z=at(stage);h=devsignals(stage);g=factors(h,b)
        base=z['previous'][:,:,3];t=z['previous'].sum(-1)
        p={k:np.clip(base+x,np.maximum(t-21,0),np.minimum(t,3)) for k,x in g.items()}
        checks=[(k,'zero') for k in p if k!='zero']+TEST
        swaps.extend(compare_pairs(d,p,checks))
        for mode,mask in groups24(d):
            y=d.Y[mask,3];vals={k:x[:,mask].mean(0) for k,x in p.items()}
            for k,ref in checks:
                u,r=vals[k],vals[ref]
                gain=(r-y)**2-(u-y)**2
                mae,c=deleted(y,u[None],r[None],np.arange(len(y))[:,None])
                rows.append(dict(stage=stage,mode=mode,n=len(y),arm=k,ref=ref,mse=gain.mean(),mae=abs(r-y).mean()-abs(u-y).mean(),
                                 ccc=cc(y,u)-cc(y,r),min_mse=(gain.sum()-gain.max())/(len(y)-1),min_mae=mae.min(),min_ccc=c.min(),
                                 both=((mae>EPS)&(c>EPS)).sum()))
    save(rows,'表566_开发参考语音与匹配差分及误差监督')
    save(swaps,'表567_开发稳定语音及差分的同分反事实互换')
def cnfolds():
    for stage in ['provided_clean','TAV43','T43','T33']:
        folds,mode=groups_for(stage)
        yield stage,folds,mode
    o=target_data();codes=o.group.astype(int)+2*(np.arange(76)>=43)
    for i in range(23,43):
        f=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=i).split(np.arange(76),codes))
        yield 'repeat_'+str(i),f,'T'
def cninputs():
    d,tr,cv,*_=fixed_data();o=target_data()
    for tag,folds,mode in cnfolds():
        for i,(ref,te) in enumerate(folds):
            path=X/f'cn_{tag}_{i}.npz'
            if path.exists():continue
            assert not np.intersect1d(ref,te).size
            h,t=augment(ref,te,mode);f=NS(tr=tr,te=te,y=d.Y,cv=cv,pred=cv.sum(1),u=t)
            g=components(f,'cn',ref)
            effects=factors(g)
            base=reconstruct(o,h,mode,te,ref,t)
            refp=projected_reference(o,ref,mode)
            q=estimates(fit(f,load('dev'),load('cn'),ref))
            effects.update(legacy=.25*q['sham'][1,:,1],legacy_local=.25*q['matched'][1,:,1])
            np.savez_compressed(path,ref=ref,te=te,p=base,pr=refp,**effects)
        if not tag.startswith('repeat') or tag.endswith('0'):print(tag,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):english();cninputs()

