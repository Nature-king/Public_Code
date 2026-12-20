"""Anchor at the current model and permit the other fits to supply directional support only."""
from total27 import *
from factor27 import factors,devsignals,officialsignals,components,NS
from freeze26 import PRED
from brief23 import row,r
def evidence27(h,auto):
    v=factors(h)
    local=v['local']
    prior=v['residual'];correction=v['err_local']-prior
    global0=np.where(auto,prior,v['dual'])
    addition=np.where(auto,correction,np.where(local*v['dual']>0,local,0.))
    alt=np.where(auto,.25*h['plain_foil'][...,2],.25*h['plain_foil'][...,1])
    alt=np.where(auto|(alt*global0>0),alt,0.)
    unpaired=np.where(auto,.25*h['plain_activity'][...,2],.25*h['plain_activity'][...,1])
    return dict(background=global0,local=addition,foil=alt,target=unpaired,ungated=correction,
            benefit=global0+addition,adaptive=v['adaptive'],global_mean=v['dual'],agreement=v['agreement'])
def newfat(z,sig,peer,peersig):
    primary=z['previous'][:,3]
    avg={k:(q+peersig[k].mean(0))*.5 for k,q in sig.items()}
    g=avg['background'];l=avg['local']
    # Apply identical updates with a voice-only or sign-reversed placebo.
    noise=avg['foil']
    return dict(none=primary,background=primary+g,localonly=primary+l,model=primary+g+l,flip=primary+g-l,
        placebo=primary+g+noise,target=primary+g+avg['target'],adaptive=primary+avg['adaptive'],
        agreement=primary+avg['agreement'],magnitude=primary+g+np.sign(g)*abs(l),
        paired_control=primary+g+np.sign(noise)*abs(l),
        pooled=.5*(primary+peer['previous'][:,:,3].mean(0))+g+l)
def revised(x,newf,t):
    q=x.copy();q[:,3]=np.clip(newf,0.,3.)
    return fixed(q,t)
def methods(z,peers):
    p=z['previous'];q=z['combined'];u=z['no_calibration']
    prior=peers['previous'].mean(0)
    new=peers['combined'].mean(0)
    lo=peers['no_calibration'].mean(0)
    # Shrink item scaling towards the reference. Retain only changes whose direction is consistent across training samples.
    delta=q-u
    contrast=peers['combined']-peers['no_calibration']
    share=(delta*contrast>0).mean(0)
    trust=np.maximum(0.,2.*share-1.)
    valid=abs(contrast.mean(0))/(abs(contrast.mean(0))+contrast.std(0)+.01)
    step=np.clip(delta,-contrast.std(0)-.05,contrast.std(0)+.05)
    return dict(plain=p,unscaled=u,all=q,half=.5*(q+u),prior_half=.5*(q+p),same_sign=u+trust*delta,
           reliability=u+valid*delta,limited=u+step,mean_scale=p+valid*delta,centre=p+step,
           pooled=.5*(p+prior),pooled_full=.5*(q+new),reference_steps=p+.5*(delta+(new-lo)),
           mixed=.5*(u+p)+.5*valid*delta)
def develop(name):
    d,b,z=at(name);h=devsignals(name);sig=evidence27(h,d.auto)
    with np.load(X/f'totals_{name}.npz') as f:t=f['discharge']
    out={};fat={};ix=np.arange(d.reps)
    for i in ix:
        a={k:x[i] for k,x in z.items()}
        peers={k:x[ix!=i] for k,x in z.items()}
        f=newfat(a,{k:x[i] for k,x in sig.items()},peers,{k:x[ix!=i] for k,x in sig.items()})
        for k,x in f.items():fat.setdefault(k,[]).append(np.clip(x,np.maximum(t[i]-21.,0.),np.minimum(t[i],3.)))
        for k,x in methods(a,peers).items():
            pred=revised(x,f['model'],t[i]);checkitems(pred,t[i])
            out.setdefault(k,[]).append(pred)
    freeze={k:np.stack(x) for k,x in out.items()};fat={k:np.stack(x) for k,x in fat.items()}
    freeze.update(previous=z['previous'],primary=z['primary'],separate=repeat(z,b)['separate'])
    return d,freeze,fat
def ability(d,models):
    rows=[]
    for g,mask in groups24(d):
        y=d.Y[mask]
        def metric(x):
            u=x[:,mask].mean(0)
            return dict(**met(y,u),item_mae=abs(u-y).mean(),item_mse=((u-y)**2).mean())
        prev=metric(models['previous'])
        for k,v in models.items():
            result=metric(v)
            rows.append(dict(stage=d.stage,mode=g,arm=k,**result,**{'gain_'+j:(prev[j]-x)*(-1 if 'ccc' in j.lower() else 1) for j,x in result.items()}))
    return rows
def choose(df):
    a=df[df['mode'].isin(['all','auto'])&~df.arm.isin(['primary','previous','separate'])]
    out=[]
    for k,h in a.groupby('arm'):
        assert len(h)==4
        u=(h.gain_item_mae>=-EPS);v=h.gain_item_mse>=-EPS
        out.append(dict(arm=k,mae=int(sum(u)),mse=int(sum(v)),both=int(sum(u&v)),passed=int(sum(u)+sum(v)),min_ccc=h.gain_item_ccc.min(),
                      min_mae=h.gain_item_mae.min(),min_mse=h.gain_item_mse.min()))
    return pd.DataFrame(out).sort_values(['both','passed','min_ccc'],ascending=False)
def run():
    rows=[]
    for stage in ['original','extra']:
        d,out,fat=develop(stage);rows.extend(ability(d,out))
        write_once(f'items_{stage}.npz',out);write_once(f'fat_{stage}.npz',fat)
    save(rows,'表571_固定疲劳和总分后七项的开发选择')
    tab=choose(pd.DataFrame(rows))
    save(tab,'表572_七项选择中双批次双人群不退步的检查')
    print(tab.head(5).round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
