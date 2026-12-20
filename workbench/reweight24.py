"""Two-population sensitivity of the moderated Chinese text update.
Source OOF item forecasts and backbone are held fixed. Resample their rows and
refit residual slopes, audio transfer, target centering, and local calibration.
"""
from transfer24 import fixed_data
from profile24 import channel,basis,x_axis,fastproj,R,NS
from hybridrisk23 import *
def offsets(tr,wt,folds,stats_en,u,q):
    d,_,cv,v,x,t,z=stats_en
    n=len(u);f=NS(tr=tr,te=np.arange(n),y=d.y[tr],cv=cv[tr],pred=cv[tr].sum(1),q=q,u=u)
    w=basis(f)
    delta=np.zeros((n,3))
    for j in ['all_content','all_stance']:
        h=np.vstack([z[j][te]-a@z[j][ref] for a,(ref,te) in zip(wt,folds)]+[np.zeros((1,z[j].shape[1]))])
        val=channel(f,w,x[j],h,np.array([n]))
        delta+=.25*x_axis(val,'f')
    return delta
def run(draws):
    d=target_data();folds,_=available();n=len(d.labels)
    en=fixed_data()
    from orient23 import cnbase
    source=np.vstack([np.arange(218),np.random.default_rng(231192).integers(0,218,size=(draws,218))])
    idx=np.random.default_rng(230710)
    count=np.vstack([np.ones(n),idx.multinomial(n,np.ones(n)/n,size=draws)])
    times=np.bincount(np.concatenate([te for _,te in folds]))
    records={};voice=d.x['low'];size=16
    data,valid=offset_controls()
    for left in range(0,len(count),size):
        ix=slice(left,left+size);mult=count[ix]
        coef,sd=sample_source(source[ix])
        G=[];U=[];Q=[];wt=[]
        for i,(ref,te) in enumerate(folds):
            w=mult[:,ref]/mult[:,ref].sum(1,keepdims=True)
            a=mult[:,te]/times[te]/n
            y=d.labels[te][:,FOCUS]
            m,t=template_cn('T',te,ref,w)
            q,_=cnbase(d.d,d.model,'T',te,ref,w)
            cn=np.clip((voice[None]-(w@voice[ref])[:,None])/sd[:,None],-4.,4.)
            sp=np.einsum('bnd,bd->bn',cn,coef)
            x=make_views(ref,w,sp);base=pair(m,np.zeros(m.shape[:2]))
            change=fitted(x,te,ref,d.labels[ref],w,[(0,1),(2,)],'exact')
            den,complete=projected(data['denial'],valid['denial'],ref,te,w,base)
            old=.5*(project(change,base)+complete)
            wt.append(w);U.append(t);Q.append(q['original'])
            G.append((a,y,old,base))
        u=np.concatenate(U,1);q=np.concatenate(Q,1)
        h=np.stack([offsets(tr,[w[j] for w in wt],folds,en,u[j],q[j]) for j,tr in enumerate(source[ix])])
        start=0
        for a,y,old,base in G:
            n0=len(y);dh=h[:,start:start+n0];start+=n0
            reg={'neutral':base,'all_three':old,'text':fastproj(old+dh,old.sum(2))}
            reg['half']=.5*(reg['text']+old)
            for k,z in reg.items():
                e=z-y
                records.setdefault(k,np.zeros((len(count),6)))[ix]+=np.sum(a[:,:,None]*stats(e*e,abs(e)),axis=1)
        if left%160==0:print('refits',left,flush=True)
    with np.load(C/'hybrid_draws.npz') as ctrl:
        for k in ('neutral','all_three'):np.testing.assert_allclose(records[k],ctrl[k][:len(count)],rtol=0,atol=1.e-8)
    out=[]
    for k in ('half','text'):
        for b in ('neutral','all_three'):
            out+=diff_table('provided_clean',k,b,n,'varies',records[b]-records[k],'conditional_source_and_target_refit')
    z=pd.DataFrame(out)
    from brief23 import row
    test=row(394,arm='half',stage='provided_clean')
    np.testing.assert_allclose(z.iloc[:6].gain.to_numpy()[[0,2,3,4,5]],[test.three,test.I,test.F,test.A,test.mae],atol=1e-7,rtol=0)
    if draws>=999:
        np.savez_compressed(R/'cn_refits.npz',**records)
        save(z,'表419_中英文双侧重训后中文文本增量的不确定性')
    print(z.query('arm=="half" and metric in ["MSE","MAE","fatigue"]')[['ref','metric','gain','low95','high95']].round(6).to_string(index=False))
if __name__=='__main__':
    import sys
    with threadpool_limits(1):run(int(sys.argv[1]) if len(sys.argv)>1 else 999)
