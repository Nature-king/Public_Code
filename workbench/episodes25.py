"""Aggregate encounter features. Contrasts separate sleep and opportunity from daily function.
No participant labels are accessed in extraction.
"""
from base25 import *
from views23 import path
def norm(x):
    return (x-x.mean(0))/x.std(0).clip(1.e-6)
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-6)
def extract(side):
    with np.load(C/f'{side}_words.npz') as z:ids=z['ids'];off=z['off'];emb=z['emb'].astype(float);qual=z['qual']
    with np.load(S/f'{side}_vital.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        slots=z['slot'];sim=z['sim'];signals=z['context'];pr=z['prob'].astype(float)
    outputs={}
    def add(k,v):outputs.setdefault(k,[]).append(v.ravel().astype(np.float32))
    for j,uid in enumerate(ids):
        a,b=off[j:j+2];sel=slots[j]
        assert sel.min()>=a and sel.max()<b
        ctx=signals[j];p=pr[j];support=p[:,:,0];pol=support-p[:,:,1]
        raw=sim[j].astype(float)
        gap=raw[:,:8:2]-raw[:,1:8:2]
        impact=pol[:,:8:2]-pol[:,1:8:2]
        # Each retrieval slot is tied to one energy or participation facet; last is an internal control.
        rows=np.arange(8);cols=rows%4
        s=gap[rows,cols];e=impact[rows,cols]
        relevance=np.maximum(raw[rows,2*cols],raw[rows,2*cols+1])
        hard=np.maximum(support[rows,2*cols],support[rows,2*cols+1])
        foil=support[:8,8:11].max(1)
        w0=ctx[:8,0].clip(1.e-6)*(.5+.5*ctx[:8,1])
        w=softmax(np.log(w0)+norm(relevance)*.45+ctx[:8,3]*.4-foil)
        direction=.5*np.tanh(s*30)+.5*e
        signed=w*direction
        nw=qual[a:b]/qual[a:b].sum()
        xp=emb[sel[:8]];mn=nw@emb[a:b];bg=xp-mn
        add('answer',w@xp);add('contextual',w@bg)
        add('impact',signed@bg)
        add('counter',w@xp-emb[sel[-1]])
        add('function',np.r_[s,e,hard,foil,ctx[:8,3],relevance])
        add('facets',np.r_[gap.mean(0),gap.max(0)+gap.min(0),w@gap[:8],w@impact[:8],w@support[:8,8:]])
        add('coverage',np.r_[hard.max(),(hard>.5).mean(),np.mean(ctx[:8,1:4],0),np.mean(foil),np.mean(abs(direction))])
        add('participation',np.r_[bg[cols<2].mean(0),bg[cols>=2].mean(0)])
        add('contrast',bg[cols>=2].mean(0)-bg[cols<2].mean(0))
        add('nli',np.c_[support[:8],pol[:8]])
        add('day',np.c_[gap[:8],raw[:8,8:11],ctx[:8,3]])
        with np.load(path(side,j)) as z:
            assert z['uid']==uid
            oi=z['offset'];au=z['emb'].astype(float);vad=z['vad'].astype(float);dur=z['length']
        # Remove each speaker's typical delivery before aggregating targeted responses.
        u=np.c_[au,vad]
        good=np.where(np.diff(oi)>0)[0]
        mat=np.zeros((b-a,u.shape[1]))
        mat[good]=np.stack([u[oi[g]:oi[g+1]].mean(0) for g in good])
        q=qual[a:b][good];q=q/q.sum()
        mu=q@mat[good];x=mat[sel[:8]-a]-mu;x[np.diff(oi)[sel[:8]-a]==0]=0.
        add('aud',w@x[:,:1024]);add('aff',w@x[:,1024:2048]);add('emph',signed@x[:,:1024])
        add('routine',x[cols>=2,:1024].mean(0)-x[cols<2,:1024].mean(0))
        add('voice',x[:,-3:])
    bank={k:np.stack(v) for k,v in outputs.items()}
    assert all(np.isfinite(v).all() for v in bank.values())
    np.savez_compressed(S/f'episode_{side}.npz',ids=ids,**bank)
@lru_cache(None)
def episodes(level):
    side='target' if level=='cn' else 'source'
    path0=S/f'episode_{side}.npz'
    if not path0.exists():extract(side)
    with np.load(path0) as z:
        ids=z['ids'];pid=dev('original').pid
        if level=='full':pid=np.r_[pid,ids[~np.isin(ids,pid)]]
        if level=='cn':pid=groups(side)
        ix=np.array([np.flatnonzero(ids==j).item() for j in pid])
        return {k:z[k][ix].astype(float) for k in z.files if k!='ids'}
if __name__=='__main__':
    with threadpool_limits(1):
        for level in ('dev','cn'):
            print(level,episodes(level)['coverage'].mean(0).round(3))

