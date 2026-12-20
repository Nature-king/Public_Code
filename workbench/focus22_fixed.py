"""Locked three-head experiment and matched controls. No fit on test responses."""
from focus22_study import *
from behavior22 import measurements,head
from seven21_model import PersonalProfile
from seven21_results import qci,ccc_boot
from person20_eval import O
import sys
PICK=('speech_sign_shared','voice_change','direction_single')
def choose(m,z,keys=PICK):
    chosen=np.column_stack([z[k][:,j] for j,k in enumerate(keys)])
    return pr(chosen,m.sum(1))
def arms(m,z):
    t=m.sum(1)
    reg=dict(assigned=choose(m,z),equal=np.mean([z[k] for k in PICK],0),
             shifted=choose(m,z,('sham_shared',*PICK[1:])),template=m)
    for i,k in enumerate(PICK):
        keys=list(PICK);keys[i]='template'
        reg['without_'+str(FOCUS[i]+1)]=choose(m,z|{'template':m},keys)
    for i in [1,2]:reg['rotate'+str(i)]=choose(m,z,np.roll(PICK,i))
    for k,p in reg.items():np.testing.assert_allclose(p.sum(1),t,atol=1e-8,rtol=0)
    return reg
def run(tag):
    pid,y,*_=get_inputs(tag)
    label,pairs,_,z=read(tag)
    np.testing.assert_array_equal(y[group_rows(tag,pid)],label)
    ids=group_rows(tag,pid)
    d=inputs(pid,vectors=False)['single']
    views=measurements(pid)
    reg=assemble(z);seen={}
    for seed,tr,te,_,s,u,q,b,w in load_folds(tag,pid):
        rep=seen.setdefault(seed,len(seen))
        row=np.searchsorted(ids,te)
        train=y[tr][:,FOCUS]
        block=z['template'][rep,row];m=block[:,FOCUS]
        outputs=head(views,tr,te,m,y[tr])
        mod=RelativeProfile.fit(train,d[tr])
        outputs['direction_single']=pr(m+mod.adjustment(d[te]),m.sum(1))
        for key,p in arms(m,outputs).items():
            if key=='template':continue
            a=reg.setdefault(key,np.full_like(z['template'],np.nan))
            a[rep,row]=complete(block,z['capacity_duet'][rep,row],p)
    for k,v in reg.items():
        assert np.isfinite(v).all() and v.min()>=-1.e-8 and v.max()<=3+1.e-8
        if k!='previous':np.testing.assert_allclose(v[:,:,FOCUS].sum(2),reg['template'][:,:,FOCUS].sum(2),atol=1e-8,rtol=0)
    np.savez_compressed(OUT/('locked_'+tag+'.npz'),**reg)
    return evaluate(tag,label,reg)
if __name__=='__main__':
    with threadpool_limits(limits=2):
        for stage_name in sys.argv[1:]:
            a=run(stage_name)
            print(stage_name,a[a.arm.isin(['template','assigned','previous','equal','shifted'])].iloc[:,[1,4,5,6,7,10,11,14,15,16]].round(6).to_string(index=False),flush=True)

