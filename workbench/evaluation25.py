"""Verify the locked record first, then compute paired outcomes. Never select on these outputs."""
from freeze25 import *
from test24 import full_results,endpoints
from partners24 import donors
from base25 import screen
def at(stage):
    check();d,_,old=full_results(stage)
    if stage=='official':
        with np.load(S/'one.npz') as z:
            b={k[3:]:z[k][None] for k in z.files if k.startswith('ab_')}
            a={k:z[k][None] for k in ['combined','no_scale','item_only','score_only']}
            u=z['total'][None]
    else:
        with np.load(S/f'profile_{stage}.npz') as v:b=dict(v)
        with np.load(S/f'total_{stage}.npz') as z:u=z['model']
        prior=old['profile']
        a=stack_output(d,lambda f:finalsum(f,prior[f.rep,f.row],b['model'][f.rep,f.row],u[f.rep,f.row],d.auto[f.row]))
    a.update(primary=old['primary'],previous=old['combined'],prev23=old['previous'])
    guard(d.total,u)
    for k in ['combined','score_only','no_scale']:
        np.testing.assert_allclose(a[k].sum(2),u,rtol=0,atol=1.e-7)
    np.testing.assert_allclose(a['item_only'].sum(2),d.total,rtol=0,atol=1.e-7)
    np.testing.assert_allclose(a['combined'][:,:,3],a['no_scale'][:,:,3],atol=1.e-7,rtol=0)
    a["profile"]=a.pop("item_only")
    return d,b,a
def run():
    allrows=[[],[],[],[]]
    for tag in ['official',*DEV]:
        d,b,z=at(tag)
        if tag=='official':
            q,i,h=diagnostics25(d,b)
            save(q,'表445_锁定活动证据在官方回顾的同小计消融')
            save(i,'表446_官方活动证据被试配对区间')
            save(sum_swaps(h),'表447_官方同分同睡眠互换与直接证据错配')
            save(donors(d,b),'表448_官方所有合格对象的同分互换对照')
        for a,r in zip(allrows,endpoints(d,z)):a.extend(r)
    for j,(z,name) in enumerate(zip(allrows,['锁定方案与原稿及上轮的总分和条目评价','按实际分段的逐人保护和误差分布','八个条目对原稿与上轮的逐项复核','按人配对重抽的总分和八项区间'])):
        save(z,'表'+str(449+j)+'_'+name)
    print(pd.DataFrame(allrows[0]).head(7).iloc[:,[4,5,6,7,9,10,11,12,13,14,18,19,21]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
