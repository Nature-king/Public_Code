"""Stage 26. Fixed subtotal mechanism separated from subsequent total and item calibration."""
from project26 import *
from mix26 import updates,estimates,lookup,fit,featurebank,load,move,stage_pairs,sum_swaps,exact_pairs
from evidence24 import individual
from policy26 import on_dev
from partners24 import donors
def profile(f,q):
    v=updates(f,q)
    a=v['mixed']
    sig=estimates(q)['matched'][1,:,1]
    h=move(a,.25*sig)
    np.testing.assert_allclose(h,v['mean_signal'],atol=1.e-10)
    return dict(model=h,template=f.m,no_resid=a,reverse=move(a,-.25*sig),sham=v['control_signal'],
                prior=v['r24'],r25=v['r25'],no_sleep=move(v['plain'],.25*sig),
                earlier=f.last,only=move(f.m,.25*sig))
def core(tag):
    d=data26(tag)
    if tag=='extra':on_dev(tag)
    q=featurebank(tag)
    b=stack_output(d,lambda f:profile(f,lookup(f,q)))
    np.savez_compressed(T/f'profiles_{tag}.npz',**b)
    return b
def bind(tag):
    d=data26(tag)
    with np.load(T/f'profiles_{tag}.npz') as u:b=dict(u)
    with np.load(T/f'policy_{tag}.npz') as u:t=dict(u)
    d.full26=b;d.total26=t['auto_y']
    checkscore(d,d.total26)
    for f in d.folds:
        f.b={k:v[f.rep,f.row] for k,v in b.items()}
        f.u26=d.total26[f.rep,f.row]
    return d
def matched(d,b):
    rows=[];counts=[]
    for f in d.folds:
        y=d.y[f.te];ac=d.pid[f.te]>=600
        obs={k:x[f.rep,f.row] for k,x in b.items()}
        tests=[('model','template','full'),('model','no_resid','added'),('model','prior','vs24'),
               ('model','no_sleep','sleep'),('prior','template','r24'),('r25','template','r25'),
               ('sham','template','sham'),('no_resid','template','mix'),('no_sleep','template','day')]
        for condition in ['total','sleep']:
            ix=exact_pairs(y.sum(1),f.s,ac,3.,groups=y[:,2] if condition=='sleep' else None)
            if not len(ix):continue
            for mode,sel in groups24(d):
                p=ix[sel[f.row][ix[:,0]]]
                if not len(p):continue
                tag=d.stage+'_'+mode+'_'+condition
                rows.extend(stage_pairs(tag,f.rep,f.num,f.te,y,f.s,ac,obs,tests,pairs=p))
                diff=p[y[p[:,0],3]!=y[p[:,1],3]]
                if len(diff):
                    rows.extend(stage_pairs(tag+'_unequal',f.rep,f.num,f.te,y,f.s,ac,obs,tests,pairs=diff))
    return rows
def run():
    for tag in ('original','interview'):core(tag)
def extra():
    core('extra')
    scores=[];t=[];obs=[];pairs=[]
    for tag in DEV:
        d=bind(tag)
        with np.load(T/f'policy_{tag}.npz') as h:scores.append(scorecard(d,dict(h)))
        t.append(metrics24(d,d.full26));obs+=individual(d,d.full26);pairs+=matched(d,d.full26)
    save(pd.concat(scores),'表491_冻结总分规则追加十次与开发三次及按访谈方式复核')
    save(pd.concat(t),'表492_固定三项总和的疲劳融合开发增量及对照')
    save(obs,'表493_固定总分和小计各消融的按人误差区间')
    save(sum_swaps(pairs),'表494_同分同睡眠与不同疲劳的开发配对证据')
    print(pd.concat(scores).query('stage=="extra" and arm=="auto_y"').iloc[:,[0,1,8,9,10,11,13,14,15]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):extra() if '--extra' in sys.argv else run()
