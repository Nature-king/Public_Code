"""Use every eligible donor. Average first within each recipient then across
recipients. The resampling unit is the observed score, grouping repeated donors,
both exchange directions, all folds and protocol strata within a repeat.
"""
from collections import defaultdict
import numpy as np
import pandas as pd
from profile19_model import reconcile
from comparisons import match_projected

class Donors:
    def __init__(self):
        self.groups=defaultdict(list)
    def add(self,tag,seed,y,group,base,delta,total,score,caliper,caps=3.,idx=None):
        true=y.sum(1)
        valid=(true[:,None]==true)&(group[:,None]==group)
        np.fill_diagonal(valid,False)
        i,j=np.where(valid)
        if not len(i):return
        if idx is None:idx=np.arange(y.shape[1])
        bounds=np.broadcast_to(caps,(y.shape[1],))
        def predict(d):
            z=base[i].copy()
            z[:,idx]=reconcile(z[:,idx]+delta[d][:,idx],z[:,idx].sum(1),np.ones(len(idx)),limits=bounds[idx])
            np.testing.assert_allclose(z.sum(1),total[i],rtol=0,atol=1e-8)
            return z
        truep,other=predict(i),predict(j)
        a,b,_=match_projected(base[i],truep,other,limits=caps)
        for matching,sel in [('all',np.ones(len(i),dtype=bool)),('caliper',abs(score[i]-score[j])<=caliper+1.e-9)]:
            for mode,v,w in [('original_size',truep,other),('equal_size',a,b)]:
                own=np.square(v-y[i]).mean(1)
                peer=np.square(w-y[i]).mean(1)
                for person in np.unique(i[sel]):
                    take=sel&(i==person)
                    self.groups[tag,seed,matching,mode].append([true[person],take.sum(),own[take].mean(),peer[take].mean()])
    def summary(self):
        out=[]
        for (tag,seed,matching,mode),rows in self.groups.items():
            values,pairs,own,peer=np.array(rows).T
            gain=peer-own
            _,key=np.unique(values,return_inverse=True)
            sizes=np.bincount(key);sums=np.bincount(key,weights=gain)
            n=len(sizes)
            if n>1:
                ix=np.random.default_rng(16371).integers(n,size=(19999,n))
                draw=sums[ix].sum(1)/sizes[ix].sum(1)
                lo,hi=np.quantile(draw,[.025,.975])
                drop=(sums.sum()-sums)/(sizes.sum()-sizes)
            else:
                lo=hi=np.nan;drop=np.array([np.nan])
            out.append(dict(group=tag,seed=seed,matching=matching,amplitude=mode,
                 people=len(rows),ordered_pairs=int(pairs.sum()),score_groups=n,own_mse=own.mean(),
                 peer_mse=peer.mean(),gain=gain.mean(),low95=lo,high95=hi,delete_score_min=drop.min(),
                 delete_score_max=drop.max(),better=sum(gain>1.e-9),worse=sum(gain< -1.e-9)))
        return pd.DataFrame(out)

