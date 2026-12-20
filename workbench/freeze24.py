"""One pre-specified 56-person run, excluding official responses from the feature and decision functions."""
from profile24 import frozen_profile,blocks24,RULE
from confirm24 import *
from precommit23 import predict_only
TRACK=('axes24','sleep24','base24','profile24','residual24','fusion24','score24','confirm24','freeze24')
def predict56():
    verify_key()
    d=data('original')
    with np.load(C/'official23_prediction.npz') as z:prior=dict(z)
    for k,x in predict_only().items():
        np.testing.assert_allclose(x,prior[k],atol=1.e-8,rtol=0)
    v=pool_features('full');h=views('full')
    tr=np.arange(218);te=np.arange(218,274)
    with np.load(OUT/'locked_official.npz') as a:
        m=a['template'][0][:,FOCUS];base=a['assigned'][0][:,FOCUS]
    with np.load(W/'edaic_midband_newfolds/cv_-1_0.npz') as a:
        cv=inner('official',-1,0,tr,a['u0'])
        assert (a['held_pid']>=600).all() and not np.intersect1d(a['train_pid'],a['held_pid']).size
        q=a['q'];u=a['u']
    prev=prior['new_fixed_profile']
    f=NS(tr=tr,te=te,pred=cv.sum(1),cv=cv,y=d.Y,u=u,q=q,prior=base,m=m,last=prev[:,FOCUS],ref=prev)
    points=propose(h,f,KEY)
    np.testing.assert_allclose(points['last'],prior['new'],atol=1e-8)
    v1=points[KEY];guard(u,v1)
    b=frozen_profile(f,v,blocks24(v))
    p=prev.copy();p[:,FOCUS]=b['model']
    for j in b:
        np.testing.assert_allclose(b[j].sum(1),m.sum(1),atol=1.e-8,rtol=0)
    full=fastproj(p,v1)
    score=fastproj(q,v1)
    for g in (score,full):
        np.testing.assert_allclose(g.sum(1),v1,atol=1e-8,rtol=0)
        np.testing.assert_allclose(g,pr(g,v1),atol=1e-8,rtol=0)
    np.testing.assert_allclose(p.sum(1),u,rtol=0,atol=1e-7)
    return dict(total=v1,profile=p,model=full,score_only=score,**{'ab_'+j:g for j,g in b.items()})
def verify():
    desc=json.loads((R/'lock.json').read_text(encoding='utf8'))
    assert desc['prediction']==sha(R/'prediction.npz')
    assert desc['plan']==sha(W/'plan24.md')
    for k in TRACK:assert desc[k]==sha(W/(k+'.py'))
def main():
    output=predict56();path=R/'prediction.npz'
    if path.exists():
        verify()
        with np.load(path) as p:
            for k,v in output.items():np.testing.assert_allclose(v,p[k],rtol=0,atol=1e-9)
    else:
        np.savez_compressed(path,**output)
        info={k:sha(W/(k+'.py')) for k in TRACK}
        info.update(n=56,total=KEY,profile=RULE+' averaged with no_resid',plan=sha(W/'plan24.md'),prediction=sha(path))
        (R/'lock.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    verify()
    print('Prediction locked',sha(path))
if __name__=='__main__':
    with threadpool_limits(1):main()
