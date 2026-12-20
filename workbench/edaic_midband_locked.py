"""Locked candidate, exploratory sensitivity. No tuning on the additional splits.
Candidate selected from several variants on the original 3x5, 218 interviews.
Use diagnostic groups only AFTER prediction. No PHQ labels for predicting held cases.
"""
import os
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import StandardScaler
W=Path(__file__).resolve().parent
FRESH=(31415,27182,16180)
def clinical(pid):
    with np.load(W/'ext_cache/edaic_clinical.npz',allow_pickle=False) as f:
        loc={int(i):j for j,i in enumerate(f['pids'])}
        z=f['GPc'][[loc[int(i)] for i in pid]].astype(float)
        assert z.shape==(len(pid),768) and np.isfinite(z).all()
        return z
def predict(train_x,test_x,t_train,inner_final,prior,final):
    x=StandardScaler().fit(train_x).transform(np.vstack([train_x,test_x]))
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-9)
    n=len(t_train)
    c=solve(x[:n]@x[:n].T+np.eye(n),t_train-inner_final,assume_a='pos')
    residual=x[n:]@(x[:n].T@c)
    strength=np.minimum(abs(final-np.median(inner_final))/np.std(inner_final),1.)
    reference=np.minimum(final,np.maximum(prior,15.))
    return {k:np.clip(v,0,24) for k,v in dict(backbone=prior,frozen=final,limit=reference,
        clinical=final+residual,unweighted=reference+residual,without_limit=final+strength*residual,
        candidate=reference+strength*residual).items()}
