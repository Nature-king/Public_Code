"""Within-person matching on duration, relative position and length. No labels or new raw recordings."""
from base26 import *
from views23 import path
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
def scale(x):return np.clip((x-x.mean(0))/(x.std(0)+1.e-6),-3,3)
def build(side):
    store={}
    with np.load(C/f'{side}_words.npz') as f:
        uid,off,emb,rel,lens,qual=[f[k] for k in ['ids','off','emb','sim','lens','qual']]
    with np.load(S/f'{side}_vital.npz') as f:
        np.testing.assert_array_equal(uid,f['ids'])
        ids,ctx,prob,similarity=[f[k] for k in ['slot','context','prob','sim']]
    for j,person in enumerate(uid):
        def add(k,v):store.setdefault(k,[]).append(np.asarray(v,np.float32).ravel())
        sl=slice(off[j],off[j+1]);slot=ids[j]-off[j];words=emb[sl].astype(float)
        with np.load(path(side,j)) as w:
            assert w['uid']==person
            length=w['length'];offset=w['offset'];voice=w['emb'].astype(float);emotion=w['vad'].astype(float)
        valid=np.diff(offset)>0;n=len(length)
        a=np.zeros((n,voice.shape[1]+3));av=np.column_stack([voice,emotion])
        for i in np.flatnonzero(valid):a[i]=av[offset[i]:offset[i+1]].mean(0)
        # Some short recordings are silent. They never serve as a matched donor.
        pos=(np.arange(n)+.5)/n
        quality=qual[sl].astype(float).clip(1.e-5)
        speed=np.log1p(lens[sl]/length.clip(.5))
        design=scale(np.c_[np.log1p(length),np.log1p(lens[sl]),np.log(quality),pos])
        sem=rel[sl].mean(1)[:,1,:]
        contrast=sem[:,5]-.5*sem[:,4]-.5*rel[sl].mean((1,2,3))
        candidates=np.flatnonzero(valid)
        sm=slot[:8];g=np.flatnonzero(valid[sm]);idx=sm[g]
        distances=cdist(design[idx],design[candidates],'sqeuclidean')
        cost=distances+1.8*scale(contrast[candidates,None]).T
        cost+=np.isin(candidates,idx)[None]*8.
        cost+=1e5*(idx[:,None]==candidates)
        cost=np.hstack([cost,cost+3.])
        ri,rj=linear_sum_assignment(cost)
        match=candidates[rj%len(candidates)]
        assert (match!=idx[ri]).all()
        u=idx[ri];q=g[ri]
        sim=similarity[j].astype(float)
        raw=prob[j].astype(float)
        cols=2*(q%4)
        score=sim[q,cols]-sim[q,cols+1]
        polarity=raw[:,:,0]-raw[:,:,1]
        direction=.5*(np.tanh(30*score)+polarity[q,cols]-polarity[q,cols+1])
        foil=raw[q,8:11,0].max(1)
        hard=raw[q,cols,0]+raw[q,cols+1,0]
        w=softmax(np.log(ctx[j,q,0].clip(1e-6))+.4*ctx[j,q,3]+hard-foil-.06*distances[ri,rj%len(candidates)]) if len(q) else np.zeros(0)
        assert len(q)>0
        dx=a[u]-a[match];dw=words[u]-words[match]
        add('energy',w@dx[:,:1024]);add('meaning',w@dw);add('expression',w@dx[:,1024:2048])
        add('polarity',(w*direction)@dw);add('stress',(w*direction)@dx[:,:1024])
        add('sham',w@a[match,:1024])
        add('info',[len(q),len(np.unique(match)),(w*hard).sum(),w@foil,w@abs(direction),w@ctx[j,q,2],w@ctx[j,q,1]])
        # Remove duration and language length before comparing late vs early answers.
        x=candidates;wt=quality[x]*np.minimum(1,length[x].clip(.1)/3)
        wt/=wt.sum()
        H=np.column_stack([np.ones(len(x)),design[x,:3]])
        R=np.eye(len(x))-H@np.linalg.solve((H.T*wt)@H+np.diag([1e-6,.15,.15,.15]),H.T*wt)
        z=pos[x];s=R@z
        b=(wt*s)@R/(.02+wt@(s*s))
        add('course',b@a[x,:1024]);add('progress',b@a[x,1024:2048]);add('topic',b@words[x])
        v=np.c_[speed[x],a[x,-3:],np.log1p(length[x]),contrast[x]]
        add('tempo',np.r_[wt@v,b@v,(wt@(v-wt@v)**2)**.5])
        # Same sign rule with onset versus maintenance separated.
        gap=direction*(1.-foil)
        add('function',np.r_[w@direction,w@gap,w@np.abs(gap),w@score,w@hard,w@foil,
                  w@(speed[u]-speed[match]),w@dx[:,-3:],(w*gap)@dx[:,-3:]])
    out={k:np.stack(v) for k,v in store.items()}
    assert all(np.isfinite(a).all() for a in out.values())
    np.savez_compressed(T/f'{side}.npz',pid=uid,**out)
@lru_cache(None)
def load(level):
    side='target' if level=='cn' else 'source';f=T/f'{side}.npz'
    if not f.exists():build(side)
    with np.load(f) as a:
        ids=a['pid'];pid=data26('original').pid
        if level=='full':pid=np.r_[pid,ids[~np.isin(ids,pid)]]
        if level=='cn':pid=groups('target')
        take=np.array([np.flatnonzero(ids==k).item() for k in pid])
        return {k:a[k][take].astype(float) for k in a.files if k!='pid'}
if __name__=='__main__':
    with threadpool_limits(1):
        old_check()
        for level in ['dev','cn']:
            v=load(level)
            print(level,v['info'].shape,v['info'].mean(0).round(3))
