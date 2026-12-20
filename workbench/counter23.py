"""No-label target fit, post hoc. Keep the third item and pair sum fixed."""
from specific23 import *
from questions23 import residual_score
@lru_cache(None)
def offset_controls():
    h=background();src={k:h.tgt[k] for k in ('denial','presence','direction','signed')}
    availability={k:h.valid for k in src}
    with np.load(C/'target_topics.npz') as f:
        off,q,p,qual=[f[k] for k in ('off','q','prob','qual')]
    content=-p[:,:,[1,3],1].mean(-1).astype(float)
    for j in range(12):
        z=[];av=[]
        for i in range(len(off)-1):
            k=slice(off[i],off[i+1])
            v=content[k];w=qual[k]/qual[k].sum()
            mask=q[k,None]==1+(np.array([[5,6,5]])+j)%12
            z.append((mask*(v-w@v)).sum(0));av.append(mask.any(0))
        if not j:
            np.testing.assert_allclose(z,src['denial'],atol=1.e-6);np.testing.assert_array_equal(av,h.valid)
        else:
            key='shift'+str(j);src[key]=np.stack(z);availability[key]=np.stack(av)
    return src,availability
def predict_no_outcomes(mod,ref,te):
    x,a=offset_controls();wu=np.ones((1,len(ref)))/len(ref)
    m,t=template_cn(mod,te,ref,wu);m=m[0]
    equal=pair(m,np.zeros(len(te)));out={'neutral':equal}
    for name,z in x.items():
        dv=residual_score(z,a[name],ref,te)
        out[name]=pair(equal,.05*difference(dv))
        if name=='denial':
            out['reversed']=pair(equal,-.05*difference(dv))
            out['complete']=project(.05*dcenter(dv),equal)
    for k,p in out.items():
        if k!='complete':
            np.testing.assert_allclose(p[:,2],equal[:,2],rtol=0,atol=1.e-9)
            np.testing.assert_allclose(p[:,:2].sum(1),equal[:,:2].sum(1),rtol=0,atol=1.e-9)
    return out
def study(tag):
    folds,mod=groups_for(tag);dt=target_data()
    times=np.bincount(np.concatenate([te for ref,te in folds]),minlength=76)
    n=(times>0).sum();fo={}
    for ref,te in folds:
        out=predict_no_outcomes(mod,ref,te);truth=dt.labels[te][:,FOCUS]
        e=out['neutral']-truth
        for k,p in out.items():
            v=p-truth
            fo.setdefault(k,np.zeros((76,6)))[te]+=stats(e*e-v*v,abs(e)-abs(v))/times[te,None]
    rows=[];r=np.random.default_rng(231204)
    w=r.multinomial(n,np.ones(n)/n,size=9999)/n
    for k,v in fo.items():
        z=v[times>0]
        ci=np.quantile(w@z[:,1],[.025,.975])
        rows.append(dict(stage=tag,n=n,arm=k,**dict(zip(['gain','pair_gain','interest','fatigue','attention','mae_gain'],z.mean(0))),pair_lo=ci[0],pair_hi=ci[1]))
    return rows
def run():
    rows=[]
    for tag in ('TAV43','T43','T33','provided_clean'):rows.extend(study(tag))
    save(rows,'表367_无中文标签拟合的保留能力陈述与话题错位检验')
    print(pd.DataFrame(rows).query("arm in ['denial','presence','complete','direction']").round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
