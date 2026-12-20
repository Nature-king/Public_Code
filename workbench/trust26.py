"""Development-only alternative. Cross-run calibration of the willingness to change a score.
Every repeat's inputs are OOF for the same participant. No new access to official labels.
"""
from peer26 import score
from evaluate26 import *
def proposals(d,z):
    def other(a):return (a.sum(0,keepdims=True)-a)/(len(a)-1)
    u=z['primary'].sum(2);p=z['previous'].sum(2);s=z['combined'].sum(2);wide=z['r25'].sum(2)
    sg=np.sign(np.clip(p,10.,14.)-p)
    mean=other(p);dlt=sg*(mean-p)
    sigma=np.sqrt((other(p**2)-mean**2).clip(0))
    up=other((wide-u)>=.099);down=other((wide-u)<=-.099)
    prob=np.where(sg>0,up,down)
    ux=other(s-u)*sg
    # Direction agreement on held-out predictions with the current respondent omitted from every fit.
    ok=.5*(other(wide-u)+other(s-u))*sg
    adj=np.clip(sg*(mean-s),0.,1.)
    displaced=(sg*(wide-u)>.099)
    tail=((p<2.)|(p>16.))
    flag=(dlt>sigma)
    policies=dict(always=adj,confident=adj*flag,agreement=adj*(prob>=.5),
        broad=adj*displaced,consensus=adj*displaced*(prob>=.5),
        strong=adj*(ux>.1),two_stage=adj*displaced*flag,
        weighted=adj*np.clip(ok,0.,1.),boundary=adj*tail,
        boundary_support=adj*tail*(prob>=.5),boundary_wide=adj*tail*displaced,
        boundary_confident=adj*tail*flag,conservative=adj*flag*(prob>=.5))
    out={'previous':p,'locked':s,'later':z['later'].sum(2)}
    for k,v in policies.items():
        out[k]=protected(s+sg*np.where(v>=.1,v*.5,0.),u,p)
    return out
def run():
    tabs=[]
    for tag in ['original','extra']:
        d,z=raw(tag);q=proposals(d,z)
        for u in q.values():checkscore(d,u)
        np.savez_compressed(T/(tag+'_trust.npz'),**q)
        tabs.append(scorecard(d,q))
    a=pd.concat(tabs);save(a,'表524_仅开发集的跨重复支持与改分保护')
    print(a.query('stage=="original" and mode=="all"').sort_values('loo_ccc',ascending=False).iloc[:5,[2,8,9,10,11,14,15,17,21]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
