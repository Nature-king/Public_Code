"""Two-sample re-fitting for the preserved-ability control. Reuse the draws and seeds of joint23."""
from hybrid23 import *
from joint23 import sample_source,diff_table
from swap23 import stage_pairs,summarize
def run(draws=1999):
    d=target_data();folds,_=available();n=len(d.labels)
    source=np.vstack([np.arange(218),np.random.default_rng(231192).integers(0,218,size=(draws,218))])
    idx=np.random.default_rng(230710)
    count=np.vstack([np.ones(n),idx.multinomial(n,np.ones(n)/n,size=draws)])
    times=np.bincount(np.concatenate([te for _,te in folds]))
    records={};voice=d.x['low'];size=24;matched=[]
    data,valid=offset_controls()
    for left in range(0,len(count),size):
        ix=slice(left,left+size);mult=count[ix]
        coef,sd=sample_source(source[ix])
        for i,(ref,te) in enumerate(folds):
            w=mult[:,ref]/mult[:,ref].sum(1,keepdims=True)
            a=mult[:,te]/times[te]/n
            y=d.labels[te][:,FOCUS]
            m,t=template_cn('T',te,ref,w)
            cn=np.clip((voice[None]-(w@voice[ref])[:,None])/sd[:,None],-4.,4.)
            sp=np.einsum('bnd,bd->bn',cn,coef)
            x=make_views(ref,w,sp);base=pair(m,np.zeros(m.shape[:2]))
            change=fitted(x,te,ref,d.labels[ref],w,[(0,1),(2,)],'exact')
            den,complete=projected(data['denial'],valid['denial'],ref,te,w,base)
            reg=hybrid(dict(neutral=base,exact=project(change,base)),dict(denial=den,complete=complete))
            reg['complete']=complete;reg['half_three']=.5*(reg['exact']+base)
            if left==0:
                pairs=[('hybrid','neutral','hybrid'),('exact','neutral','exact'),('all_three','neutral','all_three'),('complete','neutral','complete'),('all_three','half_three','added_text')]
                matched.extend(stage_pairs('provided_clean',0,i,te,d.labels[te],t[0],d.group[te],{k:v[0] for k,v in reg.items()},pairs))
            for k,z in reg.items():
                e=z-y
                records.setdefault(k,np.zeros((len(count),6)))[ix]+=np.sum(a[:,:,None]*stats(e*e,abs(e)),axis=1)
        if left%(size*18)==0:print(left,'/',draws,flush=True)
    with np.load(C/'joint_draws.npz') as control:
        for k in ('neutral','exact'):np.testing.assert_allclose(records[k],control[k],rtol=0,atol=1.e-8)
    out=[]
    for model,comparisons in [('all_three',['neutral','exact','half_three','complete']),('hybrid',['neutral','half_only','exact']),('complete',['neutral']),('denial',['neutral'])]:
        for key in comparisons:
            out+=diff_table('provided_clean',model,key,n,'varies',records[key]-records[model],'refit_EN_speech_and_CN_each_draw')
    save(out,'表370_保留能力组合的中英文双侧重训区间')
    saved=summarize(matched);save(saved,'表371_中文保留能力组合的同分同组互换')
    np.savez_compressed(C/'hybrid_draws.npz',**records)
    print(pd.DataFrame(out).query("ref=='neutral' and arm=='all_three'").iloc[:,[5,6,7,8,9]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
