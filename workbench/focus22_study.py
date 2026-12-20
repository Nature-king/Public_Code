"""Isolate the three symptom contrasts. Keep their predicted subtotal fixed to
the seven-item template and the previous predicted sleep fixed. The other four
are reprojected to their own predicted subtotal, never used as an error sink."""
from focus22_features import inputs,OUT,J,FOCUS,REST,TARGET,centered
from seven21_results import read
from seven21_model import pr,semantic
from seven21_soft import inputs as soft
from person20_eval import (np,pd,get_inputs,load_folds,group_rows,RelativeProfile,threadpool_limits,save,
                           ccc_across_rows,macro_ccc,exact_pairs,match_projected)
from person20_fit import centers
from scipy.linalg import solve
from types import SimpleNamespace
from seven21_inputs import CACHE as PREV

def database(pid,side='source'):
    d=inputs(pid,side)
    old,_=soft(side,pid)
    d.allvec=old
    return d
def readouts(y,tr,te,m,d,test=None,ref=None):
    if test is None:test=d
    assert len(y)==len(tr)
    if test is d:assert not np.intersect1d(tr,te).size
    if ref is not None:assert not np.intersect1d(te,ref).size
    def reference(v):return v[ref] if ref is not None else None
    t=m.sum(1)
    target=y[:,FOCUS]
    resid=centered(target-pr(centers(target),target.sum(1)))
    def pred(v):return pr(m+v,t)
    z={}
    for key,x in d.x.items():
        b=test.x[key]
        model=RelativeProfile.fit(target,x[tr])
        step=model.adjustment(b[te],reference(b))
        z['direction_'+key]=pred(step)
    for key,x in d.vec.items():
        b=test.vec[key]
        step=semantic(x[tr],b[te],resid,reference(b))[...,0]
        z['semantic_'+key]=pred(step)
    # Same semantic model trained with supervision from seven non-sleep items.
    r=y[:,J];r=centered(r-pr(centers(r),r.sum(1)))
    others=np.array([1,3,4,6])
    for key,x in d.allvec.items():
        b=test.allvec[key];all_step=semantic(x[tr],b[te],r,reference(b))[...,0]
        z['pooled_'+key]=pred(centered(all_step[:,TARGET]))
        # Only other symptoms supervise this ablation.
        src=centered(x[tr][:,others])
        tar=centered(b[te][:,TARGET])
        vref=centered(x[tr][:,TARGET]) if ref is None else centered(b[ref][:,TARGET])
        delta=semantic(src,tar,centered(r[:,others]),vref)[...,0]
        z['other_'+key]=pred(delta)
    # A shared slope for the three targeted contrasts on each source;
    # keep displacement modest by averaging complementary representations.
    for kind in ('contrast','context'):
        a=z['semantic_'+kind]
        b=z['pooled_'+('soft_signed' if kind=='contrast' else 'capacity')]
        z['blend_'+kind]=.5*(a+b)
    return z

def evaluate(tag,y,z,ref='template'):
    b=z[ref];a=y[:,FOCUS];table=[]
    for k,p in z.items():
        assert p.shape==y[None].shape or (p.ndim==3 and p.shape[1:]==y.shape)
        np.testing.assert_allclose(p.sum(2),b.sum(2),rtol=0,atol=1e-8)
        np.testing.assert_allclose(p[:,:,2],b[:,:,2],rtol=0,atol=1e-8)
        q=p[:,:,FOCUS]
        g=(a-b[:,:,FOCUS])**2-(a-q)**2
        h=abs(a-b[:,:,FOCUS])-abs(a-q)
        names=['interest','fatigue','attention']
        table.append(dict(stage=tag,arm=k,n=len(y),repeats=len(p),mse=np.mean((a-q)**2),mae=np.mean(abs(a-q)),ccc=macro_ccc(a,q),
             gain=g.mean(),mae_gain=h.mean(),wins=(g.mean((0,1))>1e-9).sum(),
             mse7=np.mean((p[:,:,J]-y[:,J])**2),mae7=np.mean(abs(p[:,:,J]-y[:,J])),ccc7=macro_ccc(y[:,J],p[:,:,J]),
             max_change_subtotal=abs(q.sum(2)-b[:,:,FOCUS].sum(2)).max(),
             **{v:g[:,:,i].mean() for i,v in enumerate(names)},**{v+'_mae':h[:,:,i].mean() for i,v in enumerate(names)}))
    return pd.DataFrame(table)
def assemble(z):
    m=z['template']
    t=m[:,:,FOCUS].sum(2)
    def back(x):
        a=m.copy()
        a[:,:,FOCUS]=pr(x[:,:,FOCUS].reshape(-1,3),t.ravel()).reshape((*t.shape,3))
        return a
    nz={'template':m,'previous':z['capacity_duet'],'previous_same_subtotal':back(z['capacity_duet']),
        'personal_same_subtotal':back(z['personal']),'relative_same_subtotal':back(z['relative19'])}
    return nz
def complete(base,old,part):
    v=base.copy();s=base[:,REST].sum(1)
    v[:,REST]=pr(old[:,REST],s)
    v[:,FOCUS]=part
    return v
def stage(tag):
    pid,y,*_=get_inputs(tag)
    d=database(pid)
    label,_,_,z=read(tag);ix=group_rows(tag,pid)
    np.testing.assert_array_equal(label,y[ix])
    reg=assemble(z);rmap={}
    for seed,tr,te,_,s,u,q,b,w in load_folds(tag,pid):
        rep=rmap.setdefault(seed,len(rmap))
        rows=np.searchsorted(ix,te)
        m=reg['template'][rep,rows];old=reg['previous'][rep,rows]
        out=readouts(y[tr],tr,te,m[:,FOCUS],d)
        for k,p in out.items():
            v=reg.setdefault(k,np.full_like(z['template'],np.nan))
            v[rep,rows]=complete(m,old,p)
    for k,v in reg.items():
        assert np.isfinite(v).all() and v.min()>-1.e-8 and v.max()<=3+1.e-8
        if k!='previous':np.testing.assert_allclose(v[:,:,FOCUS].sum(2),reg['template'][:,:,FOCUS].sum(2),atol=1e-8,rtol=0)
    np.savez_compressed(OUT/('tri_'+tag+'.npz'),**reg)
    return evaluate(tag,label,reg)
if __name__=='__main__':
    with threadpool_limits(limits=2):
        tab=stage('original')
        save(tab,'表293_兴趣疲劳注意力_固定三项小计的开发筛选')
        print(tab.sort_values('mse').iloc[:,[1,7,8,9,14,15,16]].round(6).to_string(index=False))

