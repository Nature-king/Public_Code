"""Selected allocation at a fixed total and fixed three-item sum."""
from separate25 import *
from evidence24 import individual
from comparisons import exact_pairs
FKEY='balance_joint'
def verify():
    from brief23 import r
    t=r(437).groupby('arm')[['F','I','A','F_mae']].min()
    a=r(438);q=a.query('comparison=="equal_size"').groupby('arm').F.min()
    assert t[(t.min(axis=1)>0)&(q.reindex(t.index)>0)].F.idxmax()==FKEY
def allocation(f,v,e,old,auto):
    b=frozen_profile(f,v,blocks24(v))
    np.testing.assert_allclose(f.p24,b['model'],atol=1.e-8)
    h=fit_response(f,e,which=['aud','impact','answer'])
    m=f.m;t=m.sum(1)
    v1=h['aud'].mean(0);v2=h['impact'][0]
    z1=h['impact'].mean(0);z2=h['answer'][0]
    def proj(p):return fastproj(p,t)
    s=np.array([-.5,1.,-.5])
    a=np.outer(np.where(auto,v1,z1),s)/4.
    g=np.outer(np.where(auto,v2,z2),s)/4.
    bal=proj(m+x_axis(b['no_sleep']-m,'ia'))
    base=.5*(bal+f.p24)
    out=dict(model=proj(base+a+g),no_resid=base,reverse=proj(base-a-g),template=m,
             prior=f.p24,no_sleep=proj(.5*(bal+b['no_sleep'])+a+g),
             first_only=proj(base+a),second_only=proj(base+g),direct=proj(bal+a+g),
             simple=proj(m+a+g),previous23=f.last)
    np.testing.assert_allclose(out['model'],combine(f,b,h,auto)[FKEY],atol=1.e-9)
    return out
def estimates(tag):
    d=dev(tag);v=pool_features('dev');e=episodes('dev')
    b=stack_output(d,lambda f:allocation(f,v,e,f.p24,d.pid[f.te]>=600))
    if tag!='extra':
        with np.load(S/f'separate_{tag}.npz') as q:np.testing.assert_allclose(q[FKEY],b['model'],atol=1e-8)
    np.savez_compressed(S/f'profile_{tag}.npz',**b)
    return d,b
def diagnostics25(d,b):
    rows=[];pairs=[]
    for f in d.folds:
        z={k:x[f.rep,f.row] for k,x in b.items()};m=d.pid[f.te]>=600
        for condition in ('total','sleep'):
            t=d.y[f.te]
            matches=exact_pairs(t.sum(1),f.s,m,3.,groups=t[:,2] if condition=='sleep' else None)
            tests=[('model','template','full'),('model','no_resid','increment'),('model','prior','change'),
                  ('model','no_sleep','sleep'),('prior','template','previous'),('no_sleep','template','day')]
            for mode,sel in groups24(d):
                k=matches if mode=='all' else matches[sel[f.row][matches[:,0]]]
                if not len(k):continue
                pairs.extend(stage_pairs(d.stage+'_'+mode+'_'+condition,f.rep,f.num,f.te,t,f.s,m,z,tests,pairs=k))
    return metrics24(d,b),individual(d,b),pairs
def study():
    verify()
    tabs=[];rows=[];pairs=[]
    for stage in DEV:
        d,b=estimates(stage);t,x,p=diagnostics25(d,b);tabs.append(t);rows.extend(x);pairs.extend(p)
    a=pd.concat(tabs)
    save(a,'表439_固定三项小计的活动证据复核与消融')
    save(rows,'表440_疲劳分配的参加者配对区间和删人复核')
    save(sum_swaps(pairs),'表441_同总分同睡眠与同模式症状互换的开发结果')
    print(a.query('arm=="model"').iloc[:,[0,1,5,6,7,8,9,12,13,14]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):study()
