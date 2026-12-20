"""Verify archived predictions by recomputing key statistics directly. No additional official scoring rule."""
from evaluate27 import *
from brief23 import row,r
from scipy.stats import binomtest
def ccc_alt(x,y):
    return 2*np.mean((x-x.mean(0))*(y-y.mean(0)),axis=0)/(x.var(0)+y.var(0)+(x.mean(0)-y.mean(0))**2)
def direct(y,x):
    t=y.sum(1);s=x.sum(1)
    a=ccc_alt(y,x);m=(t>=10)&(t<=14)
    return np.array([abs(t-s).mean(),np.linalg.norm(t-s)/np.sqrt(len(t)),ccc_alt(t,s),a.mean(),a[3],abs(y[:,3]-x[:,3]).mean(),abs(t[m]-s[m]).mean()])
def validate():
    locked()
    y,s,out=read();n=len(y)
    assert n==56
    for k,x in out.items():
        checkitems(x,x.sum(-1));p=row(573,arm=k)
        np.testing.assert_allclose(direct(y,x[0]),[p.MAE,p.RMSE,p.CCC,p.item_ccc,p.F_ccc,p.F_mae,p.middle],atol=1.e-8,rtol=0)
    for k in ('model','previous','combined','replay_separate','protected_separate'):
        for ref in ('primary','previous'):
            if k=='previous' or k=='combined':continue
            p=row(578,arm=k,ref=ref,rule='one');q=[]
            for j in range(n):
                ix=np.arange(n)!=j
                q.append((direct(y[ix],out[k][0,ix])-direct(y[ix],out[ref][0,ix]))*[-1,-1,1,1,1,-1,-1])
            m=np.min(q,0)
            np.testing.assert_allclose(m[[0,2,3,4,5]],[p.mae_min,p.ccc_min,p.item_min,p.F_min,p.F_mae_min],rtol=0,atol=1.e-8)
    for key in ['model','protected_separate']:
        for b in ('previous','primary'):
            for j in range(5):guard(out[b][j].sum(1),out[key][j].sum(1))
    for i in range(561,592):assert len(r(i)),i
    with np.load(X/'replay.npz') as a:
        for k,x in a.items():np.testing.assert_allclose(x,out['replay_'+k],rtol=0,atol=1e-9)
    q=r(562);assert len(q)==50 and q.n_check.sum()==2180 and q.max_all.max()<1e-7
    print('Reproduced locked baselines, 47 official arms, matched scores, all primary deletion checks and all protections.')
def exchanges():
    y,s,raw0=read();t=y.sum(1);F=y[:,3];rows=[]
    # Use differences between the pre-existing factorial controls to avoid creating any new model.
    for name in ['total','sleep']:
        p=exact_pairs(t,s,np.ones(56,bool),3.,groups=y[:,2] if name=='sleep' else None)
        assert len(np.unique(p))==2*len(p)
        assert np.all(t[p[:,0]]==t[p[:,1]])
        if name=='sleep':np.testing.assert_array_equal(y[p[:,0],2],y[p[:,1],2])
        for k,r0 in [('localonly','none'),('model','background'),('model','none'),('replay_separate','replay_none')]:
            for j in range(5):
                x=raw0[k][j,p];b=raw0[r0][j,p]
                donor=fixed(b+(x-b)[:,::-1],b.sum(-1))
                amp=np.minimum(abs(x[:,:,3]-b[:,:,3]),abs(donor[:,:,3]-b[:,:,3]))
                u=b[:,:,3]+amp*np.sign(x[:,:,3]-b[:,:,3]);v=b[:,:,3]+amp*np.sign(donor[:,:,3]-b[:,:,3])
                err=((F[p]-v)**2-(F[p]-u)**2).mean(1)
                rec=aggregate(err,np.ones(len(err)),t[p[:,0]])
                if j==0 and k in ['model','replay_separate']:
                    q=row(581,condition=name,pairs_type='strict',subset='all',rule='equal',arm=k,ref=r0)
                    np.testing.assert_allclose(rec['gain'],q.gain,atol=1.e-8,rtol=0)
                rows.append(dict(arm=k,ref=r0,layout=j,match=name,pairs=len(p),wins=(err>EPS).sum(),losses=(err< -EPS).sum(),**rec))
    save(rows,'表592_五种分折下保留局部差异的同分归属检验')
    print(pd.DataFrame(rows).query("arm=='localonly' and layout==0")[['match','pairs','gain','low','high']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):validate();exchanges()
