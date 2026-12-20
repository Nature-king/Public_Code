"""Sensitivity: rerank the same total candidates in each development training fold.
Only one inner partition is available. No nested mode transfer fit is assumed.
"""
from confirm24 import *
from nested23 import inner_data,bank as accumulate
def run():
    d=data('original');v=views('dev')
    with np.load(R/'risk_original.npz') as a:pred=dict(a)
    a=d.total.copy();records=[]
    for f in d.folds:
        n=len(f.tr)
        g=NS(Y=f.y,n=n,stage='inner',reps=1,auto=d.pid[f.tr]>=600)
        candidates={}
        for h,fold in inner_data(d,f):
            accumulate(candidates,propose(v,fold),h,n)
        q=audit_score(g,{k:x[None] for k,x in candidates.items()})
        def score(t):
            z=q[q['mode']==t].set_index('arm')
            return np.sqrt(z.mae_gain.clip(lower=0)*z.ccc_gain.clip(lower=0))
        z=q.groupby('arm')[['mae_gain','ccc_gain']].min()
        ok=(z.min(1)>0)&(q.query('mode=="all"').set_index('arm')[['loo_mae','loo_ccc']].min(1)>0)
        rank=np.sqrt(score('auto')*score('all'))
        pick=rank[ok].idxmax() if ok.any() else 'primary'
        records.append(dict(fold=f.num,repeat=f.rep,n=n,n_auto=g.auto.sum(),eligible=ok.sum(),choice=pick))
        a[f.rep,f.row]=pred[pick][f.rep,f.row]
    # Independent decision to route by the observed protocol is a post-hoc development check.
    p=pred[KEY];m=pred['last'];mix=np.where(d.auto,p,m)
    save(records,'表401_每折只用训练人群重选总分的记录')
    z=audit_score(d,dict(primary=d.total,model=p,last=m,nested=a,posthoc_protocol=mix))
    save(z,'表402_总分重选及区分访谈模式的敏感性')
    np.savez_compressed(R/'nested.npz',nested=a)
    print(z.query('arm in ["nested","posthoc_protocol"]')[['mode','arm','mae_gain','ccc_gain','joint']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
