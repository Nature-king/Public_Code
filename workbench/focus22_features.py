"""Competing semantic explanations on self-reports. Participant-only order indexing."""
import numpy as np
from scipy.special import softmax
from focus22_inputs import OUT,W
from seven21_model import CACHE,centered,directional_channels,J
from types import SimpleNamespace
FOCUS=np.array([0,3,6])
REST=np.array([1,4,5,7])
TARGET=np.array([0,2,5])

def inputs(pid,side='source',vectors=True):
    with np.load(OUT/(side+'.npz')) as f,np.load(CACHE/(side+'.npz')) as old:
        np.testing.assert_array_equal(f['ids'],old['ids'])
        lut={str(x):i for i,x in enumerate(f['ids'])}
        ix=np.array([lut[str(x)] for x in pid]);assert len(set(ix))==len(ix)
        off=old['offset'];slot=f['slots'][ix]
        sim=f['sim'].astype(float);prob=f['probs'].astype(float)
        qual=f['qual'];indices=np.searchsorted(f['unique'],slot)
        np.testing.assert_array_equal(f['unique'][indices],slot)
        if vectors:emb=old['vectors'].astype(float)
    pos=slot-off[ix,None,None]
    np.testing.assert_allclose(prob.sum(3),1.,atol=1.e-5)
    # Apply all three sets of hypotheses to the very same utterance.
    nli=prob[...,1]-prob[...,0]
    val=.5*(nli[...,0]-nli[...,1])
    foil=prob[:,:,2,1]
    def own(score):return score[indices,np.arange(3)[None,:,None]]
    d=own(val);single=own(nli[...,0])
    f=own(foil);p=qual[slot]
    # A second symptom need not exclude the first, so soft competition never erases the whole cue.
    contrast=own(softmax(3*np.abs(val),axis=1))
    separated=d*p*(1-f)
    split=separated*(.5+1.5*contrast)
    h=sim[slot,np.arange(3)[None,:,None]]
    lex=.5*(h[:,:,:,0]+h[:,:,:,3]-h[:,:,:,1]-h[:,:,:,4])
    raw={'single':single,'dual':d,'qualified':separated,'specific':split,'lex':lex}
    block={k:directional_channels(z,pos) for k,z in raw.items()}
    block['spurious']=directional_channels(f,pos)
    if not vectors:return block
    v=emb[slot]
    def pooled(a):
        return centered(np.einsum('nkt,nktd->nkd',a,v))
    vec={'topic':pooled(np.ones_like(d)/6),'confident':pooled(softmax(abs(d)*3,2)),
         'specific':pooled(softmax(abs(split)*3,2)),
         'orient':pooled(softmax(split*3,2)-softmax(-split*3,2))}
    # A symmetric text contrast over all turns, not restricted to the six NLI candidates.
    whole={k:[] for k in ('context','signed','contrast','foils')}
    for i in ix:
        s=slice(off[i],off[i+1]);z=.5*(sim[s,:,:3]+sim[s,:,3:])
        b=emb[s]-emb[s].mean(0)
        def norm(x):return (x-x.mean(0))/x.std(0).clip(1.e-6)
        common=z.mean((1,2),keepdims=True)
        evidence=norm(z[:,:,:2]-.5*(common+z[:,:,2:]))
        w=softmax(2*evidence+np.log(qual[s,None,None]),axis=0)
        whole['context'].append((.5*w.sum(2)).T@b)
        whole['contrast'].append((w[:,:,0]-w[:,:,1]).T@b)
        whole['signed'].append((.5*w.sum(2)*norm(centered(z[:,:,0]-z[:,:,1]))).T@b)
        whole['foils'].append(softmax(2*norm(centered(z[:,:,2])),axis=0).T@b)
    vec.update({k:centered(np.stack(v)) for k,v in whole.items()})
    return SimpleNamespace(vec=vec,x=block,coverage=(abs(d)>.3).any(2),ignored=f.mean(2),overlap=(slot[:,:,None,:,None]==slot[:,None,:,None,:]).any(4).mean(3))

