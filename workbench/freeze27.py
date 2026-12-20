"""One locked official package. Selection uses development tables and simulated controls only."""
from allocate27 import *
from freeze26 import HASHES as PRIOR
import sys
from pathlib import Path
ITEM='reference_steps';TOTAL='discharge'
PATH=X/'locked_pack.npz';LOCK=X/'commit.json'
SOURCES=[W/k for k in ['plan27.md','recipe27.md']]+[W/(k+'.py') for k in 'backbone27 rebuild27 replay27 context27 voice27 experiment27 factor27 chinese27 total27 allocate27 freeze27'.split()]
SOURCES+=[X/'replay.npz',X/'voice_apply.npz',X/'source_contrast.npz',PRED]
SOURCES+=[W/(k+'.py') for k in 'ensemble26 trust26 robust26'.split()]
SOURCES+=[X/f'apply{i}.npz' for i in range(50)]
def precheck():
    verify()
    assert r(572).iloc[0].arm==ITEM and r(572).iloc[0].both==4
    for tag in ['extra','original']:
        for g in ['auto','all']:
            x=r(565);x=x[(x.stage==tag)&(x['mode']==g)&(x.aggregation=='pooled')]
            assert x.loc[x.loo_ccc.idxmax(),'arm']==TOTAL
def locked():
    precheck()
    info=json.loads(LOCK.read_text(encoding='utf8'))
    assert info['primary']=='model' and info['sha']==checksum(PATH)
    for p in SOURCES:assert checksum(p)==info['files'][p.name],p
    return info
def produce():
    precheck()
    d=data26('original');tr=np.arange(218);te=np.arange(218,274)
    with np.load(PRED) as p:anchor={k:p[k] for k in p.files if not k.startswith('ab_')}
    with np.load(W/'edaic_midband_newfolds/cv_-1_0.npz') as z:
        cv=inner('official',-1,0,tr,z['u0']);auto=z['held_pid']>=600
        assert auto.all() and not np.intersect1d(z['train_pid'],z['held_pid']).size
        np.testing.assert_array_equal(d.pid,z['train_pid'])
        f=NS(tr=tr,te=te,y=d.Y,pred=cv.sum(-1),cv=cv,u=z['u'])
        s=z['s']
    old=anchor['previous'];a=anchor['primary'].sum(1);b=old.sum(1)
    h=components(f,'full');sig=evidence27(h,auto)
    bg=bank();v=officialsignals();layouts=[]
    with np.load(X/'replay.npz') as p:replays=dict(p)
    for k in range(5):
        ix=layout(k);z,ab=unpack(bg,ix)
        hs={key:x[ix,np.arange(56)[None,:]] for key,x in v.items()}
        ps=evidence27(hs,auto)
        head={j[5:]:x for j,x in z.items() if j.startswith('head_')}
        t=step26(z);u=anchor['combined'].sum(1)
        q=policy(a,b,u,{j:z[j].sum(-1) for j in ['primary','previous','r25','combined']},t,head,*moments(f.y,f.cv))
        target=q[TOTAL];guard(a,target);guard(b,target)
        fa=newfat(anchor,sig,z,ps);ii=methods(anchor,z)
        data={key:anchor[key] for key in ['primary','previous','combined','r25','later']}
        for j,x in replays.items():data['replay_'+j]=x[k]
        for j in ['separate','previous','sham','none']:
            p=replays[j][k];data['protected_'+j]=fixed(p,protected(p.sum(1),a,b))
        for j,fat in fa.items():data[j]=revised(ii[ITEM],fat,target)
        for j in ['plain','unscaled','all','half','prior_half','mean_scale','pooled_full']:
            data['items_'+j]=revised(ii[j],fa['model'],target)
        for j in ['weighted','locked','previous','naive','consistent','direct','joint']:
            data['total_'+j]=revised(ii[ITEM],fa['model'],q[j])
        data['score_only']=fixed(old,target)
        data['no_split']=fastproj(revised(ii[ITEM],fa['model'],b),target)
        data['linear_mix']=.5*(anchor['combined']+old)
        for j,x in data.items():
            checkitems(x,x.sum(1))
            if j in ['primary','previous','combined','r25','later'] or j.startswith('replay_'):continue
            guard(a,x.sum(1));guard(b,x.sum(1))
        np.testing.assert_allclose(data['model'].sum(1),target,atol=1e-8)
        layouts.append(data)
    return {**{j:np.stack([v[j] for v in layouts]) for j in layouts[0]},'s':s}
def run():
    a=produce();code=write_once(PATH.name,a)
    if not LOCK.exists():
        msg=dict(n=56,primary='model',item=ITEM,score=TOTAL,voice='err_local',layout=0,repeat_seed=27001,
               sha=code,files={p.name:checksum(p) for p in SOURCES})
        LOCK.write_text(json.dumps(msg,indent=2),encoding='utf8')
    print('Verified',len(a),locked()['sha'])
if __name__=='__main__':
    with threadpool_limits(1):run()
