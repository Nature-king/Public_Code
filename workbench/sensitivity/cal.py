from edaic_conditional_profile_reconciliation import study_inputs,score_inputs,reconcile,threadpool_limits,np
from pathlib import Path
D=Path(__file__).resolve().parent
from edaic_item_evidence_prototype import Corpus
from sklearn.model_selection import KFold
with threadpool_limits(2):
    (truth,total,ev,prior,*_),tr,te,_=study_inputs('official')
    pid=Corpus().pids
    print('ready')
    def run(a,b,label):
        fn=D/f'cal_{label}.npz'
        if fn.exists():return
        _,_,q,u=score_inputs(truth,total,ev,prior,a,b)
        x=reconcile(q,u,np.ones(8))
        print(label,np.mean(abs(u-total[b])),np.mean(abs(x-truth[b])),flush=True)
        np.savez(fn,q=x,u=u,y=truth[b],pid=pid[b])
    run(tr,te,'off')
    for seed in (2024,42,7):
        for i,(a,b) in enumerate(KFold(5,shuffle=True,random_state=seed).split(tr)):run(tr[a],tr[b],f'{seed}_{i}')

