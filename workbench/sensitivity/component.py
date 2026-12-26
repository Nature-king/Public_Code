"""Post-hoc component removals. No changes to the base model or existing weights."""
from fold import *
from score24 import risks,energy,features_for,regression,prob
from confirm24 import KEY,evaluate
from views23 import counts,path,groups
def equal_roles(pid):
    # Flatten the acoustic speaker proxy only; retain window selection and duration cutoff.
    allids=groups('source');lookup={int(x):i for i,x in enumerate(allids)}
    a={k:[] for k in ('L4long','L12long','L4center')}
    for p in pid:
        with np.load(path('source',lookup[int(p)])) as rec:
            assert rec['uid']==p
            offsets=rec['offset'];valid=np.flatnonzero(np.diff(offsets)>0)
            audio=rec['emb'].astype(float);dur=rec['length'][valid]
            feats=np.stack([audio[offsets[i]:offsets[i+1]].mean(0) for i in valid])
            w=(dur>=3.).astype(float)
            if w.sum()==0:w[:]=1.
            w/=w.sum()
            lo=feats[:,:1024]
            a['L4long'].append(counts(lo,w))
            a['L12long'].append(counts(feats[:,1024:],w))
            a['L4center'].append(np.r_[w@lo,lo.mean(0)-w@lo])
    return {k:np.array(z,dtype='f').astype(float) for k,z in a.items()}
def no_voice_total(f,v):
    _,P,G=features_for(v,f,['semantics'])
    rows={'previous':prob(P,f),'item':prob(P+energy(f,True),f)}
    return risks(f,rows,regression(G['semantics'],f,.7),KEY)[KEY]
def run():
    d=data('original');off=np.load(W/'edaic_midband_newfolds/cv_-1_0.npz')
    pid=np.r_[d.pid,off['held_pid']]
    v=pool_features('full');h=views('full');x=blocks24(v)
    alt=equal_roles(pid);ve=v|alt;he=h|alt
    def avg(f,a):
        return .5*(profile(f,a,'mixed-both-half-prior')+profile(f,a,'sleep-both-half-prior'))
    def test(f):
        a=deltas(f,v,x)
        plain=NS(**vars(a));plain.p=pair(f.prior,.5*(difference(f.prior)+difference(f.m)))
        plain.snd=np.zeros_like(a.snd);plain.align=np.zeros_like(a.align);plain.react=np.zeros_like(a.react)
        even=NS(**vars(a));even.p=acoustic(f,ve)
        full=evaluate(h,f)['model'];new=no_voice_total(f,h);eq=evaluate(he,f)['model']
        out={}
        for key,da in [('full',a),('no_encoder',plain),('flat_role',even),('no_sleep',NS(**(vars(a)|{'s':np.zeros_like(a.s)}))),('no_direct',NS(**(vars(a)|{'snd':0.,'dirn':0.,'txt':0.}))),('no_ia',NS(**(vars(a)|{'align':0.,'react':0.})))]:
            q=f.ref.copy();q[:,FOCUS]=avg(f,da)
            np.testing.assert_allclose(q.sum(1),f.u,atol=2e-6,rtol=0)
            out[key+'_fixed']=q
            out[key]=fastproj(q,{'no_encoder':new,'flat_role':eq}.get(key,full))
        return out
    for tag in ['original','interview','official']:
        if tag!='official':
            cur=data(tag);bank=stack_output(cur,test)
            a=cur.p.copy();a[:,:,FOCUS]=np.load(R/f'profile_{tag}.npz')['model']
            check=fastproj(a,np.load(R/f'total_{tag}.npz')['model'])
            y=cur.Y
        else:
            train=np.arange(218);cv=inner('official',-1,0,train,off['u0'])
            with np.load(OUT/'locked_official.npz') as z:
                f=NS(tr=train,te=np.arange(218,274),pred=cv.sum(1),cv=cv,y=d.Y,u=off['u'],q=off['q'],prior=z['assigned'][0][:,FOCUS],m=z['template'][0][:,FOCUS],ref=np.load(C/'official23_prediction.npz')['new_fixed_profile'])
            bank={k:a[None] for k,a in test(f).items()}
            check=np.load(R/'prediction.npz')['model'][None]
            y=np.load(D/'cal_off.npz')['y']
            np.testing.assert_array_equal(off['held_pid'],np.load(D/'cal_off.npz')['pid'])
        np.testing.assert_allclose(bank['full'],check,rtol=0,atol=1e-7)
        print(tag,{k:round(((q-y)**2).mean(),6) for k,q in bank.items()})
        np.savez(D/f'components_{tag}.npz',**bank)
if __name__=='__main__':
    with threadpool_limits(1):run()
