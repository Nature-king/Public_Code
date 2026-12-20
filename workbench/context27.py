"""Within-interview residuals and disjoint reference speech. No target labels or transcripts are needed."""
from channels26 import *
from scipy.special import softmax
X=W/'review27_local'
def make(side):
    features={}
    with np.load(C/f'{side}_words.npz') as f:
        uid,off,emb,lens,qual=[f[k] for k in ['ids','off','emb','lens','qual']]
    with np.load(S/f'{side}_vital.npz') as f:
        np.testing.assert_array_equal(uid,f['ids'])
        slot,context,proba,similarity=[f[k] for k in ['slot','context','prob','sim']]
    def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-7)
    for i,pid in enumerate(uid):
        def add(k,x):features.setdefault(k,[]).append(np.atleast_1d(x).astype('float32').ravel())
        sl=slice(off[i],off[i+1]);words=emb[sl].astype(float)
        with np.load(path(side,i)) as h:
            assert pid==h['uid']
            duration=h['length'];offset=h['offset'];av=h['emb'].astype(float);emotion=h['vad'].astype(float)
        pos=(np.arange(len(duration))+.5)/len(duration);n=len(pos);valid=np.diff(offset)>0
        qual0=qual[sl].astype(float).clip(.001)
        v=np.zeros((n,2051))
        for j in np.flatnonzero(valid):v[j]=np.column_stack((av[offset[j]:offset[j+1]],emotion[offset[j]:offset[j+1]])).mean(0)
        ph=slot[i,:8]-off[i];ix=np.flatnonzero(valid[ph])
        cols=2*(ix%4);ctx=context[i,ix]
        prob=proba[i,ix].astype(float);sim=similarity[i,ix].astype(float)
        idx=np.arange(len(ix))
        def direct(x):return x[idx,cols]-x[idx,cols+1]
        polarity=direct(prob[:,:,0]-prob[:,:,1])
        signed=np.tanh(.5*(30*direct(sim)+polarity))
        conf=prob[idx,cols,0]+prob[idx,cols+1,0];distractor=prob[:,8:11,0].max(1)
        evidence=np.log(ctx[:,0].clip(.001))+.45*ctx[:,3]+conf-distractor+.3*np.abs(signed)
        order=np.argsort(-evidence,kind='stable')
        k=max(1,min(len(ix),8,valid.sum()//4))
        chosen=[];seen=set()
        for j in order:
            if ph[ix[j]] not in seen:
                chosen.append(j);seen.add(ph[ix[j]])
                if len(chosen)==k:break
        a=np.array(chosen);target=ph[ix[a]];all0=np.flatnonzero(valid&~np.isin(np.arange(n),target))
        assert len(target)>0 and len(all0)>=2 and not np.intersect1d(target,all0).size
        weight=softmax(evidence[a]);s=signed[a]
        design=scale(np.c_[np.log1p(duration),np.log1p(lens[sl]),np.log(qual0),pos])
        dist=cdist(design[target],design[all0],'sqeuclidean')
        # Same number of reference partners. A second, disjoint pool estimates baseline speech.
        u,j=linear_sum_assignment(dist);pair=all0[j[np.argsort(u)]]
        rest=all0[~np.isin(all0,pair)]
        assert len(rest)>0 and len(target)==len(pair)
        control_weights=(qual0[rest]*np.minimum(duration[rest].clip(.2),5.))**.5
        control_weights/=control_weights.sum()
        ref=control_weights@v[rest]
        D=design[rest];mu=control_weights@D
        # Fit length/quality/position slopes only to non-target, non-partner turns, shrinking short interviews.
        A=D-mu;rw=A.T*control_weights[None,:]
        coef=np.linalg.solve(rw@A+(4./len(rest)+.10)*np.eye(4),rw@(v[rest]-ref))
        e=v-ref-(design-mu)@coef
        # Corrected deviations, scale relative to within-person residual variation.
        norm=(control_weights@(e[rest]**2))**.5
        r=e/(norm+.5*norm.mean()+1.e-6)
        for lab,w0 in [('target',target),('placebo',pair)]:
            add(lab,weight@r[w0,:1024]);add(lab+'_emo',weight@r[w0,1024:2048])
            add(lab+'_signed',(weight*s)@r[w0,:1024])
            add(lab+'_words',(weight*s)@(words[w0]-control_weights@words[rest]))
        add('reference',ref[:1024]);add('tone',ref[1024:2048]);add('variation',norm[:1024])
        add('paired',weight@v[pair,:1024])
        add('difference',weight@(r[target,:1024]-r[pair,:1024]))
        add('stance',(weight*s)@(r[target,:1024]-r[pair,:1024]))
        add('absolute',weight@v[target,:1024])
        same=np.clip((unit(r[target,:1024])@unit(r[target,:1024]).T).mean(),0,1)
        add('audit',[n,valid.sum(),len(target),len(rest),1./(weight@weight),weight@np.abs(s),weight@(1.-distractor[a]),same])
    z={k:np.stack(v) for k,v in features.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    np.savez_compressed(X/f'{side}_contrast.npz',ids=uid,**z)
@lru_cache(None)
def channel(level):
    side='target' if level=='cn' else 'source';p=X/f'{side}_contrast.npz'
    if not p.exists():make(side)
    with np.load(p) as h:
        pid=data26('original').pid;ids=h['ids']
        if level=='full':pid=np.r_[pid,ids[~np.isin(ids,pid)]]
        if level=='cn':pid=groups('target')
        ind=np.array([np.flatnonzero(ids==j).item() for j in pid])
        return {k:h[k][ind].astype(float) for k in h.files if k!='ids'}
def run():
    records=[]
    for tag in ['dev','full','cn']:
        parts=channel(tag)['audit']
        if tag=='full':parts=parts[218:]
        for j,k in enumerate(['turns','valid','target','reference','effective','intensity','specificity','consistency']):
            v=parts[:,j];records.append(dict(stage=tag,n=len(v),feature=k,minimum=v.min(),median=np.median(v),mean=v.mean(),maximum=v.max()))
    save(records,'表561_自适应局部话轮和独立参考语音的覆盖')
    print(pd.DataFrame(records).query('feature in ["reference","target"]').to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
