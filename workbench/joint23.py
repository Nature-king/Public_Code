"""Uncertainty in the cross-lingual speech pathway, resampling both source and target.
Only the E-DAIC speech direction, CMDC reference means and CMDC calibration are refitted.
Backbone, text queries, feature selection and evaluation split memberships remain fixed.
"""
from axesrisk23 import *
from pathlib import Path
def sample_source(ind):
    d=dataset('original')
    x=pool_features('dev')['low']
    result=[];sd=[]
    for tr in ind:
        a=training_slope(x[tr],tr,d.Y[tr])
        result.append(a.beta/np.sqrt(len(a.beta)));sd.append(a.sd)
    return np.stack(result),np.stack(sd)
def run(draws=1999):
    d=target_data();folds,_=available();n=len(d.labels)
    source=np.vstack([np.arange(218),np.random.default_rng(231192).integers(0,218,size=(draws,218))])
    idx=np.random.default_rng(230710)
    count=np.vstack([np.ones(n),idx.multinomial(n,np.ones(n)/n,size=draws)])
    times=np.bincount(np.concatenate([te for _,te in folds]))
    records={};voice=d.x['low'];size=24
    for left in range(0,len(count),size):
        ix=slice(left,left+size);mult=count[ix]
        coef,sd=sample_source(source[ix])
        for ref,te in folds:
            w=mult[:,ref]/mult[:,ref].sum(1,keepdims=True)
            a=mult[:,te]/times[te]/n
            y=d.labels[te][:,FOCUS]
            m,t=template_cn('T',te,ref,w)
            cn=np.clip((voice[None]-(w@voice[ref])[:,None])/sd[:,None],-4.,4.)
            sp=np.einsum('bnd,bd->bn',cn,coef)
            if not left:np.testing.assert_allclose(sp[:1],transfer_score(voice,ref,w[:1],english_axis()),rtol=0,atol=1.e-8)
            x=make_views(ref,w,sp);base=pair(m,np.zeros(m.shape[:2]))
            reg={'neutral':base}
            for k,des in [('exact',[(0,1),(2,)]),('exact_no_voice',[(1,),(2,)]),('exact_no_topic',[(0,),()])]:
                change=fitted(x,te,ref,d.labels[ref],w,des,'exact')
                reg[k]=project(change,base)
            for k,z in reg.items():
                e=z-y
                records.setdefault(k,np.zeros((len(count),6)))[ix]+=np.sum(a[:,:,None]*stats(e*e,abs(e)),axis=1)
        if left%(size*12)==0:print(left,'/',draws,flush=True)
    with np.load(C/'refit_draws.npz') as control:
        for k,g in records.items():
            np.testing.assert_allclose(g[0],control[k][0],rtol=0,atol=1.e-8)
            if k in ('neutral','exact_no_voice'):np.testing.assert_allclose(g,control[k][:len(g)],rtol=0,atol=1.e-8)
    out=[]
    for key in ('neutral','exact_no_voice','exact_no_topic'):
        out+=diff_table('provided_clean','exact',key,n,'varies',records[key]-records['exact'],'refit_EN_speech_and_CN_each_draw')
    save(out,'表363_中英双侧同时重抽并重训英文语音方向与中文校准')
    np.savez_compressed(C/'joint_draws.npz',**records)
    print(pd.DataFrame(out).query("ref=='neutral'").iloc[:,[5,6,7,8,9]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
