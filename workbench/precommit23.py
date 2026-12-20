"""Save one upgrade's outputs with the questionnaire targets outside the prediction function."""
from scoreaudit23 import views,choices,locked,CHOICE
from fixed23 import *
from hashlib import sha256
import json
def predict_only():
    assert choices(pd.read_csv(next(O.glob('表331_*')))).iloc[0].arm==CHOICE
    train=dataset('original');v=pool_features('full')
    tr=np.arange(218);te=np.arange(218,274)
    # Verify the first 218 rows are identical to those at development.
    h=views('full')
    for k,x in views('dev').items():np.testing.assert_allclose(h[k][:218],x,rtol=0,atol=1.e-10)
    with np.load(W/'edaic_midband_newfolds/cv_-1_0.npz') as f:
        np.testing.assert_array_equal(f['train_pid'],train.pid)
        ids=groups('source')
        np.testing.assert_array_equal(ids[~np.isin(ids,train.pid)],f['held_pid'])
        cv=inner('official',-1,0,tr,f['u0'])
        fold=NS(tr=tr,te=te,pred=cv.sum(1),cv=cv,y=train.Y,u=f['u'],q=f['q'])
    raw=locked(h,fold)
    with np.load(OUT/'locked_official.npz') as a:
        old=a['assigned'][0];m=a['template'][0]
    np.testing.assert_allclose(m.sum(1),fold.u,atol=1e-7,rtol=0)
    p=predict(v,v,tr,te,train.Y,main_only=True)
    corrected=old.copy()
    corrected[:,FOCUS]=bank(m[:,FOCUS],old[:,FOCUS],p)['blend']
    # Identical, bounded sum projection to isolate the effect of the personalized allocation.
    full=pr(corrected,raw['proposed'])
    baseline=pr(fold.q,raw['proposed'])
    for r in (full,baseline):
        np.testing.assert_allclose(r.sum(1),raw['proposed'],atol=1.e-8,rtol=0)
    return dict(primary=raw['primary'],new=raw['proposed'],new_fixed_profile=corrected,combined=full,score_only=baseline,old=fold.q)
def main():
    reg=predict_only()
    path=C/'official23_prediction.npz'
    if path.exists():
        with np.load(path) as z:
            for k,a in reg.items():np.testing.assert_allclose(z[k],a,atol=1.e-8,rtol=0)
    else:np.savez_compressed(path,**reg)
    desc={'adjustment':CHOICE,'profile':KEY,'n':56,'sha256':sha256(path.read_bytes()).hexdigest()}
    with open(C/'official_prediction_record.json','w') as f:json.dump(desc,f)
    print('Source alignment passed. One fixed prediction saved per participant.',desc)
if __name__=='__main__':
    with threadpool_limits(1):main()

