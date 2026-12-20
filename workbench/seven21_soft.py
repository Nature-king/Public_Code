"""All-turn alternatives with a residual column for non-specific content.
Each symptom receives at most six turn equivalents and still fewer when
the interview is short. Candidate weights are computed separately per interview.
"""
from seven21_model import J,NEW,CACHE,centered,semantic,pr,np,template
from scipy.special import softmax
from person20_eval import get_inputs,load_folds,threadpool_limits,save
from seven21_study import metrics
from person20_fit import centers

def attention(score):
    n,k=score.shape
    cap=min(6.,n/(2.*k))
    marg=np.r_[np.full(k,cap),n-k*cap]
    # Entropic transport to seven equally sized slots and a background slot.
    K=np.exp(np.c_[score,np.zeros(n)].clip(-15.,15.))
    r=marg/n
    for i in range(500):
        a=1./(K@r)
        r=marg/(K.T@a)
        if i%5==4 and abs(a*(K@r)-1).max()<1.e-7:break
    G=a[:,None]*K*r
    assert np.max(abs(G.sum(1)-1))<1.e-5
    np.testing.assert_allclose(G.sum(0),marg,atol=1e-8)
    return G[:,:k]/cap

def inputs(name,ids):
    with np.load(CACHE/(name+'.npz')) as f:
        lut={str(k):j for j,k in enumerate(f['ids'])}
        ix=[lut[str(i)] for i in ids]
        v=f['vectors'].astype(float);off=f['offset']
        s,p,a=[f[k][:,J] for k in ('sim','pos','neg')]
    feat={};info=[]
    for i in ix:
        r=slice(off[i],off[i+1])
        sim=(s[r]+.5*(p[r]+a[r]))*.5
        def standard(x):
            return (x-x.mean(0))/x.std(0).clip(1.e-5)
        score=2*standard(centered(sim))
        orient=standard(centered(p[r]-a[r]))
        turn=v[r]-v[r].mean(0)
        for tag,weights in [('soft',softmax(score,axis=0)),('capacity',attention(score))]:
            feat.setdefault(tag,[]).append(weights.T@turn)
            feat.setdefault(tag+'_signed',[]).append((weights*orient).T@turn)
            info.append((len(turn),tag,(1/(weights**2).sum(0)).mean(),(weights.sum(1)).max()))
    return {k:centered(np.stack(x)) for k,x in feat.items()},info

def local_predictions(f,y,tr,te,source,test=None,ref=None):
    if test is None:test=source
    s=f.sum(1)
    # Seven relative labels only. Never use held scores or held sleep responses.
    y=y[:,J]
    resid=centered(y-pr(centers(y),y.sum(1)))
    out={}
    for key,vec in source.items():
        v=test[key];test_ref=None if ref is None else v[ref]
        delta=semantic(vec[tr],v[te],resid,test_ref)[...,0]
        out[key]=pr(f+delta,s)
    return out

def extend(stage):
    with np.load(NEW/('res_'+stage+'.npz')) as f:
        y=f['labels'];z={k:f[k] for k in f.files if k not in ['labels','pairs','overlap']}
    out={'shrink_only':.5*(z['template']+z['personal']),'duet':.5*(z['text_balanced']+z['personal']),
          'matched_duet':.5*(z['text_matched']+z['personal']),'legacy_duet':.5*(z['text_legacy']+z['personal'])}
    pid,labels,_,_=get_inputs(stage)
    vec,_=inputs('source',pid)
    by={}
    from person20_eval import group_rows
    ids=group_rows(stage,pid)
    np.testing.assert_array_equal(y,labels[ids])
    for seed,tr,te,_,s,u,q,b,w in load_folds(stage,pid):
        row=np.searchsorted(ids,te)
        rr=by.setdefault(seed,len(by))
        base=z['template'][rr,row][:,J]
        for key,p in local_predictions(base,labels[tr],tr,te,vec).items():
            a=out.setdefault(key,z['template'].copy())
            a[rr][np.ix_(row,J)]=p
    for key in vec:out[key+'_duet']=.5*(z['personal']+out[key])
    for k,v in out.items():
        np.testing.assert_allclose(v.sum(2),z['personal'].sum(2),atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(v[:,:,2],z['personal'][:,:,2],atol=1e-9)
    np.savez_compressed(NEW/('soft_'+stage+'.npz'),**out)
    return metrics(stage,y,z|out)
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=2):
        for tag in sys.argv[1:]:
            a=extend(tag)
            if tag=='original':
                save(a,'表258_非睡眠七项_双路与整段检索开发集筛选')
                print(a.iloc[-12:,[1,4,5,6,7,8]].sort_values('mse').round(6).to_string(index=False))

