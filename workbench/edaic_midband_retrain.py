"""New outer seeds on existing development participants. Cache predictions privately.
Reuse exact pooled features, refitting TF-IDF, PCA, scalers, global models and
the item head at every required level. Check shortcut against the original.
"""
import os,sys,time
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from edaic_midband_locked import W,FRESH
sys.path.insert(0,str(W.parent/'Public_Code'))
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from global_scores import Corpus,MeanReplacementFeatures,global_predictions
from directional import blend_margins,evidence_features,predict_fold,projection_weights
from evidence import load_original_evidence
from concurrent.futures import ProcessPoolExecutor
O=W/'edaic_midband_newfolds'
class Views(MeanReplacementFeatures):
    def prepare(self,dev):
        corpus=self.corpus
        # Vocabulary acts as column indices. Every term absent in the fit fold
        # or found in <2 training documents receives zero weight.
        vec=CountVectorizer(dtype=np.float64)
        self.rows=vec.fit_transform(corpus.documents).astype(bool)
        txt=[words[:len(a)] for words,a in zip(corpus.texts,self.text_embeddings)]
        self.ptr=np.cumsum([0]+list(map(len,txt)))
        self.tc=vec.transform([v for vv in txt for v in vv])
        self.tc.data=1.+np.log(self.tc.data)
        self.emb=np.vstack(self.text_embeddings)
        if len(dev):
            j=dev[:174]
            z=super().tfidf_view(j,dev)
            np.testing.assert_allclose(self.tfidf_view(j,dev),z,atol=1.e-10,rtol=0.)
    def tfidf_view(self,train,indices):
        df=np.asarray(self.rows[train].sum(0)).ravel()
        idf=np.where(df>=2,np.log((len(train)+1)/(df+1))+1.,0.)
        bow=self.tc.copy();bow.data*=idf[bow.indices]
        m=np.asarray(normalize(bow,copy=False).sum(1)).ravel()
        pooled=[]
        for i in indices:
            s=slice(self.ptr[i],self.ptr[i+1])
            v=m[s]@self.emb[s] if m[s].sum()>1.e-9 else np.zeros(1024)
            pooled.append(v/max(np.linalg.norm(v),1.e-12))
        return np.stack(pooled)
def init():
    global c,x,h,l,dev,test,limit
    limit=threadpool_limits(limits=2)
    c=Corpus('F:/dataset/AVEC2019-EDAIC',W/'ext_cache')
    dev=np.where(c.split!='test')[0];test=np.where(c.split=='test')[0]
    x=Views(c);x.prepare(dev)
    f,a,b,pos=load_original_evidence(c,W)
    h,l=evidence_features(blend_margins(f,a,b),pos)
def produce(tr,te):
    assert len(np.intersect1d(tr,te))==0 and np.isin(tr,dev).all()
    oof=np.full((len(tr),8),np.nan)
    for i,j in KFold(5,shuffle=True,random_state=42).split(tr):
        oof[j]=global_predictions(x,c,tr[i],tr[j],include_total=False)
    assert np.isfinite(oof).all()
    s,b=global_predictions(x,c,tr,te)
    q=predict_fold(c.items[tr],oof,s,b,h[tr],h[te],l[tr],l[te])
    return s.clip(0,24),q.total,q.projected_profiles[0],b.clip(0,3),projection_weights(c.items[tr],oof)
def job(spec):
    seed,k=spec
    name=O/f'cv_{seed}_{k}.npz'
    if name.exists():
        with np.load(name) as f:assert f['u0'].shape==f['tr'].shape
        return 'cached '+name.stem
    start=time.monotonic()
    if seed==-1:tr,te=dev,test
    else:
        i,j=list(KFold(5,shuffle=True,random_state=seed).split(dev))[k];tr=dev[i];te=dev[j]
    s,u,q,b,w=produce(tr,te)
    u0=np.full(len(tr),np.nan)
    for a,r in KFold(5,shuffle=True,random_state=42).split(tr):
        u0[r]=produce(tr[a],tr[r])[1]
    assert np.isfinite(u0).all()
    if seed==2024:
        with np.load(W/'edaic_overlap_frozen_folds'/f'development_{seed}_{k}.npz') as f:
            np.testing.assert_array_equal(dev[f['held']],te)
            for z,z0 in [(u0,f['inner'].sum(1)),(u,f['total']),(q,f['score'][0])]:
                np.testing.assert_allclose(z,z0,atol=2.e-6,rtol=0.)
    np.savez_compressed(name,tr=tr,te=te,s=s,u=u,u0=u0,q=q,b=b,w=w,train_pid=c.pids[tr],held_pid=c.pids[te])
    return f'{seed} {k} done {time.monotonic()-start:.1f}s'
if __name__=='__main__':
    O.mkdir(exist_ok=True)
    specs=[(s,k) for s in FRESH for k in range(5)]
    if '--official' in sys.argv:
        init();print(job((-1,0)),flush=True)
    else:
        init();print(job((2024,0)),flush=True)
        if '--check' not in sys.argv:
            with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
                for msg in pool.map(job,specs):print(msg,flush=True)

