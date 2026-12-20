"""One prospective prediction pass on the historical official inputs; questionnaire data for these rows are not needed."""
from final26 import *
from freeze25 import obtain as old_predict
from bridge25 import score25 as prior_proposals
from stress25 import protected
from policy26 import policy,heads,fuse
from hashlib import sha256
import json
FILES='base26 channels26 project26 score26 distribution26 symptom26 mix26 policy26 combined26 interact26 balance26 tilt26 final26 freeze26'.split()
HASHES=[W/(k+'.py') for k in FILES]+[W/'plan26.md',S/'commit.json',W/'bridge25.py',W/'stress25.py']
LOCK=T/'lock.json';PRED=T/'predict.npz'
def checksum(p):return sha256(p.read_bytes()).hexdigest()
def verify():
    old_check()
    h=json.loads(LOCK.read_text(encoding='utf8'))
    assert h['n']==56 and h['prediction']==checksum(PRED)
    for p in HASHES:assert h['sha'][p.name]==checksum(p),p
    return h
def training_input():
    old_check()
    d=data26('original')
    tr=np.arange(218);te=np.arange(218,274)
    with np.load(S/'one.npz') as f:old=dict(f)
    with np.load(R/'prediction.npz') as f:b24=dict(f)
    with np.load(C/'official23_prediction.npz') as f:earlier=f['new_fixed_profile'];primary=f['old']
    with np.load(OUT/'locked_official.npz') as f:
        m=f['template'][0][:,SUB];prior=f['assigned'][0][:,SUB]
    with np.load(W/'edaic_midband_newfolds/cv_-1_0.npz') as a:
        np.testing.assert_array_equal(a['train_pid'],d.pid)
        peers=a['held_pid'];auto=peers>=600
        assert auto.all() and not np.intersect1d(peers,d.pid).size
        cv=inner('official',-1,0,tr,a['u0'])
        q=a['q'];u=a['u']
    np.testing.assert_allclose(primary,q,atol=1e-7)
    ids=groups('source')
    np.testing.assert_array_equal(ids[~np.isin(ids,d.pid)],peers)
    for k,z in signals2('dev').items():np.testing.assert_allclose(z,signals2('full')[k][tr],rtol=0,atol=1.e-9)
    a24={k[3:]:x for k,x in b24.items() if k.startswith('ab_')}
    a25={k[3:]:x for k,x in old.items() if k.startswith('ab_')}
    f=NS(tr=tr,te=te,auto=auto,y=d.Y,train_auto=d.auto,cv=cv,pred=cv.sum(1),q=q,u=u,
         m=m,prior=prior,ref=earlier,last=earlier[:,SUB],v24=b24['total'],p24=b24['ab_model'],a24=a24,a25=a25,wide=old['total'])
    latest=prior_proposals(d,f,views('full'),f.wide)['robust']
    f.z25=protected(latest,u,f.v24)
    new=policy(f,fuse(f,heads(f,'full')))
    f.u26=new['auto_y']
    q0=fit(f,load('full'))
    f.b=profile(f,q0)
    out=allocation(f,evidence(f,'full'))
    from freeze25 import finalsum
    later=finalsum(f,b24['profile'],f.a25['model'],f.z25,auto)['combined']
    out.update(previous=b24['model'],primary=primary,r25=old['combined'],later=later)
    for key in ['previous','r25','primary','later','combined']:
        checkitems(out[key],dict(previous=f.v24,r25=f.wide,primary=u,later=f.z25,combined=f.u26)[key])
    for g in [u,f.v24]:guard(g,out['combined'].sum(1))
    return dict(**out,**{'ab_'+k:p for k,p in f.b.items()})
from score26 import signals as signals2
def run():
    z=training_input()
    if PRED.exists():
        verify()
        with np.load(PRED) as f:
            assert set(z)==set(f.files)
            for k,x in z.items():np.testing.assert_allclose(f[k],x,rtol=0,atol=1.e-8)
    else:
        assert not LOCK.exists()
        np.savez_compressed(PRED,**z)
        h=dict(n=56,policy='auto_y',evidence='mean_signal',interference='same_direction',calibration='center',
            sha={p.name:checksum(p) for p in HASHES},prediction=checksum(PRED))
        LOCK.write_text(json.dumps(h,indent=2),encoding='utf8')
    print('Verified',verify()['prediction'])
if __name__=='__main__':
    with threadpool_limits(1):run()
