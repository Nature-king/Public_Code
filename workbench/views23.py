"""Harmonize interview responses across languages at the recorded answer unit.
No questionnaire values or speaker IDs are used as predictors.
"""
from affect23 import C,W,D,path,groups,cn_folder
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
def normalize(x,w):
    c=x-np.tensordot(w,x,axes=(0,0))
    return np.clip(c/np.maximum(1e-6,np.tensordot(w,c*c,axes=(0,0))**.5),-3,3)
def center(x):return x-x.mean(0,keepdims=True)
def counts(x,w):
    mu=np.tensordot(w,x,axes=(0,0))
    return np.concatenate([mu,np.sqrt(np.tensordot(w,(x-mu)**2,axes=(0,0)))],axis=-1)
def resample_order(length,pos,qual,rng):
    # Near-neighbor random cyclic shift groups within an interview.
    z=np.stack([length,pos,qual],axis=1)
    idx=np.arange(len(z));order=idx.copy()
    while len(idx)>=2:
        j=rng.choice(idx)
        dist=((z[idx]-z[j])**2).sum(1)
        k=min(4,len(idx));k=5 if len(idx)==5 else k
        take=idx[np.argsort(dist)[:k]]
        order[take]=np.roll(take,rng.integers(1,k))
        idx=idx[~np.isin(idx,take)]
    return order
def build(side,seed=0,sham_only=False):
    with np.load(C/f'{side}_words.npz') as f:ids,off,emb,sim,slots,qual,lens=[f[k] for k in ('ids','off','emb','sim','sel','qual','lens')]
    with np.load(C/f'{side}_meaning.npz') as f:
        np.testing.assert_array_equal(f['slots'],slots)
        prob=f['prob'].astype(float)
    np.testing.assert_array_equal(groups(side),ids)
    cn=side=='target'
    rng=np.random.default_rng(23901+seed)
    out={}
    for i,pid in enumerate(ids):
        s=slice(off[i],off[i+1]);slot=slots[i]-off[i]
        def add(name,x):
            assert np.isfinite(x).all(),name
            out.setdefault(name,[]).append(np.asarray(x,dtype=np.float32))
        n=off[i+1]-off[i]
        text=emb[s].astype(float)
        p=qual[s];w=p/p.sum()
        length=np.log1p(lens[s])
        with np.load(path(side,i)) as f:
            assert f['uid']==pid
            dur=f['length'];ofs=f['offset'];vad=f['vad'].astype(float);au=f['emb'].astype(float)
        assert len(dur)==n and ofs[-1]==len(vad)
        use=np.diff(ofs)>0
        idx=np.flatnonzero(use)
        assert len(idx)>=6
        seg=[slice(ofs[k],ofs[k+1]) for k in idx]
        audio=np.stack([au[k].mean(0) for k in seg])
        res=np.stack([np.r_[vad[k].mean(0),vad[k].std(0),vad[k][-1]-vad[k][0]] for k in seg])
        if cn:
            q=np.array([int(k.stem[1:]) for k in sorted(cn_folder(pid).glob('Q*.txt'))])
            pos=(q-1)/11.
        else:pos=np.linspace(0,1,n)
        weights=p[idx];weights=weights/weights.sum()
        tempo=np.log1p(np.maximum(dur[idx],0.))
        speed=np.log1p(lens[s][idx]/np.maximum(dur[idx],.5))
        timing=np.stack((tempo,speed,pos[idx]),1)
        za=normalize(timing,weights)
        nuisance=np.column_stack((np.ones(len(idx)),za[:,:1],za[:,2:],normalize(p[idx,None],weights)))
        def partial(x):
            return x-nuisance@np.linalg.solve(nuisance.T@(weights[:,None]*nuisance)+np.diag([1.e-6,.25,.25,.25]),nuisance.T@(weights[:,None]*x))
        # A mean is removed per speaker. Condition response features on duration and progression.
        v=normalize(partial(np.c_[res,speed]),weights)
        h=partial(audio)
        sc=sim[s].astype(float)
        both=.5*sc[:,int(cn)]+.5*sc.mean(1)
        topic=normalize(both[:,:,5]-.5*both.mean((1,2))[:,None]-.25*both[:,:,4],w)
        sel=softmax(1.6*topic+np.log(p[:,None]),axis=0)
        rel=.5*(both[:,:,[0,2]]-both[:,:,[1,3]])
        zn=normalize(rel,w)
        z=zn.mean(2)
        top=softmax(1.6*topic[idx]+np.log(p[idx,None]),axis=0)
        signed=top*z[idx]
        order=resample_order(za[:,0],za[:,2],normalize(p[idx,None],weights).ravel()*.5,rng)
        def audio_views(av,hidden,postfix):
            level=top.T@av
            inter=signed.T@av
            a,b=np.split(hidden,2,1)
            add('react'+postfix,np.c_[level,inter])
            add('prosody'+postfix,top.T@b)
            add('embsign'+postfix,signed.T@b)
            add('earlysign'+postfix,signed.T@a)
            add('pacing'+postfix,np.stack([level[:,0],level[:,2],level[:,-1],inter[:,0],inter[:,2],inter[:,-1]],1))
        audio_views(v[order],h[order],'_swap')
        if sham_only:continue
        audio_views(v,h,'')
        add('affect',np.r_[counts(res,weights),counts(v,weights),counts(timing,weights)[:2],counts(timing,weights)[3:5],za[:,2]@(weights[:,None]*v)])
        add('tone',counts(audio[:,1024:],weights))
        add('low',counts(audio[:,:1024],weights))
        add('overview',w@text)
        add('disc',np.r_[counts(quality_matrix(p,length),w),np.log1p(n),np.mean(use)])
        add('topic',(sel-w[:,None]).T@text)
        add('stance',(sel*z).T@(text-w@text))
        # Matched positive and negative assertions use the same answer. Include neutral mass.
        pr=prob[i]
        s0=pr[:,:,:,1]-pr[:,:,:,0]
        ent=pr[:,:,:,1];foil=ent[:,:,4]
        d=.5*(s0[:,:,[0,2]]-s0[:,:,[1,3]])
        supported=np.maximum(ent[:,:,[0,2]],ent[:,:,[1,3]])
        hit=.5*(1+np.minimum(1,p[slot]*2))*(1-.75*foil)
        sal=softmax(1.2*topic[slot,np.arange(3)[:,None]]+np.log(p[slot]),axis=1)
        # Keep facet and negation channels until training.
        clean=d*hit[:,:,None]
        agg=np.sum(sal[:,:,None]*clean,axis=1)
        extrema=np.max(clean,axis=1)+np.min(clean,axis=1)
        nlic=np.c_[agg,extrema,clean.mean(1),np.sum(clean*supported,axis=1)/(1+supported.sum(1))]
        add('facet',nlic)
        add('raw',np.c_[d.mean(1),d.max(1)+d.min(1)])
        add('foil',np.c_[foil.mean(1),foil.max(1),np.sum(sal*foil,1)])
        add('content',np.c_[np.sum(sel[:,:,None]*rel,axis=0),rel.max(0)+rel.min(0),np.sum(sel[:,:,None]*zn,axis=0)])
        add('context',np.c_[(sel*topic).sum(0),both[:,:,5].max(0),np.sum(sel*both[:,:,5],0),np.sum(sel*both[:,:,4],0)])
        add('reliability',np.c_[np.abs(clean).max(1),(hit[:,:,None]*supported).max(1)])
        support=softmax(2.5*abs(clean).mean(2)+np.log(p[slot]),axis=1)
        add('evidence',np.einsum('kt,ktd->kd',support,text[slot])-w@text)
        add('polar',np.einsum('kt,ktd->kd',support*clean.mean(2),text[slot]-w@text))
        add('direct',np.c_[nlic.mean(1),np.sum(sel*z,0),foil.max(1)])
        add('quality',np.r_[n,len(idx),len(vad),np.mean(qual[s]>.5),np.mean(supported),np.mean(np.abs(d)),np.mean(foil),np.mean(res[:,:3],0),np.std(res[:,:3],0),len(np.unique(slot))])
    return ids,{k:np.stack(a) for k,a in out.items()}
def quality_matrix(p,x):return np.stack((p,x,x*p),1)
def load(side,pid=None):
    with np.load(C/f'{side}_profiles.npz') as a:
        ids=a['ids'];lookup={str(v):i for i,v in enumerate(ids)}
        ix=np.array([lookup[str(v)] for v in pid]) if pid is not None else np.arange(len(ids))
        assert len(set(ix))==len(ix)
        return {k:a[k][ix].astype(float) for k in a.files if k!='ids'}
if __name__=='__main__':
    with threadpool_limits(1):
        for side in ['source','target']:
            ids,out=build(side)
            np.savez_compressed(C/f'{side}_profiles.npz',ids=ids,**out)
            print(side,len(ids),out['quality'].sum(0)[:3],out['quality'].mean(0)[3:].round(4),flush=True)

