"""Smooth within-interview speaker contrasts and duration-matched response pooling.
The response probability is a proxy only. It never uses diagnoses or manual turn labels."""
from views23 import *
from meaning23 import texts
from scipy.special import expit
import re
def cos(y):
    return y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1.e-6)
def pool(side):
    with np.load(C/f'{side}_words.npz') as f:
        ids=f['ids'];off=f['off'];v=f['emb'].astype(float);q=f['qual'];sim=f['sim'].mean(1);lens=f['lens']
    cn=side=='target'
    store={}
    def put(k,x):
        assert np.isfinite(x).all()
        store.setdefault(k,[]).append(x.astype(np.float32))
    for i,(pid,utts) in enumerate(zip(ids,texts(side,ids))):
        with np.load(path(side,i)) as f:
            assert f['uid']==pid
            length=f['length'];ofs=f['offset'];vec=f['emb'].astype(float);vad=f['vad'].astype(float)
        p=slice(off[i],off[i+1]);seg=np.repeat(np.arange(len(utts)),np.diff(ofs))
        midx=np.flatnonzero(np.diff(ofs)>0)
        aa=np.stack([vec[ofs[k]:ofs[k+1]].mean(0) for k in midx])
        early=aa[:,:1024]
        text=v[p];len_t=lens[p]
        prompt=np.array([bool(re.search(r'^(?:how |did you|what |do you|would you|could you|are you|have you|tell me|has |where |when |why |is there|who |describe |can you|were you)|\?$',u,re.I)) for u in utts])
        person=np.array([bool(re.search(r'\b(i|me|mine|my|myself|we|our)\b',u,re.I)) for u in utts])
        if cn:
            role=np.ones(len(utts));prompt[:]=False;person[:]=True
        else:
            # Approximate roles from text then update by within-session similarity in the acoustic space.
            pos=person[midx]&(~prompt[midx])&(len_t[midx]>=5)
            neg=prompt[midx]&(~person[midx])
            pa=np.zeros(len(utts))
            if pos.sum()>=3 and neg.sum()>=3:
                anchors=cos(early-early.mean(0))
                gap=anchors@(anchors[pos].mean(0)-anchors[neg].mean(0))
                pa[midx]=np.clip(gap/np.maximum(1e-6,gap.std()),-3,3)
            role=expit(.7+2*person.astype(float)-4*prompt+1.5*pa)
        def norm(w):
            if w.sum()<1e-9:w=np.ones_like(w)
            return w/w.sum()
        imp=norm(role*np.minimum(1.,length/3)*np.minimum(1.,(len_t+1)/5.))
        dur3=(length[midx]>=3.)
        w=norm(imp[midx])
        long=norm(role[midx]*dur3)
        # Equal weight to each answer. Match 3 s waveform windows before pooling.
        for name,src in [('L4',aa[:,:1024]),('L12',aa[:,1024:])]:
            put(name+'self',counts(src,w))
            put(name+'long',counts(src,long))
            delta=(src-long@src)
            put(name+'center',np.r_[long@src,(norm(1.-role[midx])@src)-(long@src)])
        clipw=norm(np.maximum(1.e-6,role[seg])*(length[seg]>=3.))
        put('all3',counts(vec[:,:1024],clipw))
        put('mood',counts(vad,clipw))
        put('selftext',imp@text)
        put('print',np.r_[imp@text-mean(text),imp@text])
        desc=sim[p][:,:,5]-.3*sim[p][:,:,4]
        topical=softmax(1.6*normalize(desc,imp)+np.log(imp[:,None]+1.e-7),axis=0)
        put('selftopic',topical.T@text)
        put('profile',np.array([role.mean(),np.mean(prompt),person.mean(),(imp@role),dur3.mean(),sum(dur3),np.median(length[midx])]))
    return dict(ids=ids,**{k:np.stack(a) for k,a in store.items()})
def mean(x):return x.mean(0)
def read(side,ids):
    with np.load(C/f'pool_{side}.npz') as h:
        lookup={str(x):i for i,x in enumerate(h['ids'])};ix=[lookup[str(k)] for k in ids]
        return {k:h[k][ix].astype(float) for k in h.files if k!='ids'}
if __name__=='__main__':
    with threadpool_limits(1):
        for side in ['source','target']:
            x=pool(side)
            np.savez_compressed(C/f'pool_{side}.npz',**x)
            print(side,x['profile'].mean(0).round(3),'min long count',x['profile'][:,5].min())

