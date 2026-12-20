"""Rebuild the locked outputs, compare against hashes and all candidate matrices. No model choice."""
import freeze26
from robust26 import *
from return26 import rebuild
from brief23 import r,row
def check():
    freeze26.verify();freeze26.run()
    for name in ('official','extra','original','interview'):
        d,b,z=at(name)
        for k,x in z.items():
            checkitems(x,x.sum(-1))
        a=z['combined']
        for k in ['primary','previous']:guard(z[k].sum(-1),a.sum(-1))
        for k in ['primary','previous','combined','no_gate','no_calibration','profile']:
            m=row(505 if name=='official' else 500,stage=name,mode='all',arm=k)
            q=[met(d.Y,x) for x in z[k]]
            for col in ['MAE','CCC','RMSE','item_ccc']:
                np.testing.assert_allclose(np.mean([o[col] for o in q]),m[col],rtol=0,atol=1.e-8)
        if name not in ('extra','original'):continue
        out=rebuild(d,z)
        with np.load(T/f'return_{name}.npz') as ff:
            for k,v in out.items():np.testing.assert_allclose(v,ff[k],atol=1.e-8,rtol=0)
        for k in ['previous','reference7','separate','whole','guarded']:
            u=out[k].mean(0);checkitems(u,u.sum(1))
            m=row(552,stage=name,mode='all',arm=k)
            for col,x in met(d.Y,u).items():np.testing.assert_allclose(m[col],x,atol=1.e-8,rtol=0)
            if k=='previous':continue
            for v in ['primary','previous']:
                s=z[v].mean(0).sum(1);t=u.sum(1)
                if name=='original' and v=='primary':
                    # Recorded in 533. Mean predictions can have disjoint sets of uniformly safe totals.
                    assert np.all(abs(d.Y.sum(1)-t)[(d.Y.sum(1)>=10)&(d.Y.sum(1)<=14)]<=abs(d.Y.sum(1)-s)[(d.Y.sum(1)>=10)&(d.Y.sum(1)<=14)]+EPS)
                    val=max((abs(i-t)-abs(i-s)).max() for i in range(10,15))
                    np.testing.assert_allclose(val,row(533,stage='original',mode='all',arm='combined').primary_worst_excess,atol=1.e-8)
                else:guard(s,t)
            y=d.Y;ref=out['previous'].mean(0);n=len(y)
            def gains(g):
                one,two=met(y[g],u[g]),met(y[g],ref[g])
                return [two['MAE']-one['MAE']]+[one[q]-two[q] for q in ('CCC','item_ccc','F_ccc')]
            a=np.array([gains(np.arange(n)!=i) for i in range(n)])
            p=row(555,stage=name,mode='all',arm=k)
            assert p.four==np.all(a>EPS,1).sum()
            np.testing.assert_allclose(a.min(0),[p.min_MAE,p.min_CCC,p.min_item,p.min_F],rtol=0,atol=1.e-8)
        print(name,'verified',flush=True)
    for idx in range(482,558):assert len(r(idx)),idx
    s=r(548);assert s.sum_max.max()<EPS
    for z in [r(548),r(556)]:
        for name in ('provided_clean','TAV43','T43','T33'):
            base=z[(z.stage==name)&(z.arm=='kept')].iloc[0]
            q=z[z.stage==name];np.testing.assert_allclose(q.ccc-base.ccc,q.ccc_gain,atol=1.e-8)
            np.testing.assert_allclose(base.MAE-q.MAE,q.mae_gain,atol=1.e-8)
            np.testing.assert_allclose(base.MSE-q.MSE,q.all8,atol=1.e-8)
    print('Prediction, sum, range, 10-14 protection, deletion and 76 nonempty result tables verified. Table 533 exception to uniform pooled protection for initial 3 reproduced.')
if __name__=='__main__':
    with threadpool_limits(1):check()
