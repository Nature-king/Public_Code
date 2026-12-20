"""English coefficients, no Chinese response scores for fitting.
Audio/text alignment is at answer level; unobserved timing covariates set neutral.
Conditional intervals hold the opposite (unlabeled) group and fitted models fixed.
"""
from focus22_fixed import *
from focus22_features import softmax,W
from seven21_model import CACHE,features
from person20_cmdc import prepare,predict,targets,inner_items
from score21_margin import build
from ordinal22 import posterior,protect,check
from sklearn.model_selection import KFold
from text20_multi import unit_gram
from seven21_inputs import CACHE as PREV
from pathlib import Path
def cn_audio(ids):
    from phq_cross_cohort_features import cmdc_segments
    text,groups=cmdc_segments(ids)
    with np.load(OUT/'target.npz') as f,np.load(CACHE/'target.npz') as z:
        np.testing.assert_array_equal(f['ids'],z['ids']);table={str(k):i for i,k in enumerate(f['ids'])}
        sim=f['sim'].astype(float);qual=f['qual'];off=z['offset']
    turns=[];bins=[];sham=[]
    for j,pid in enumerate(ids):
        i=table[str(pid)]
        s=slice(off[i],off[i+1])
        assert len(groups[j])==len(qual[s])
        with np.load(OUT/'cmdc'/f'{j:03d}.npz') as f:
            assert str(f['id'])==str(pid)
            bins.append(f['win'])
            raw=f['turn'];dur=f['duration'];order=f['order']
        valid=raw[:,-1]>0
        # Average text features across the clauses sharing a single recording.
        g=np.asarray(groups[j]);matches=np.unique(g)
        take=matches[valid[matches]]
        assert len(take)>=4
        take=np.array([g0 for g0 in order if g0 in take])
        x=np.stack([sim[s][g==k].mean(0) for k in take]);wt=np.array([qual[s][g==k].mean() for k in take])
        w=wt/wt.sum()
        def norm(x):
            u=x-w@x
            return np.clip(u/np.sqrt(w@(u*u)).clip(1e-5),-4,4)
        # No fabricated per-clause timestamps.
        z=norm(np.column_stack((raw[take,:-1],np.log1p(dur[take]),np.zeros((len(take),2)))))
        pos=.5*(x[:,:,0]+x[:,:,3]);neg=.5*(x[:,:,1]+x[:,:,4])
        alpha=softmax(1.5*norm(centered(.5*(pos+neg)))+np.log(w[:,None]+1.e-12),axis=0)
        scaled=alpha*norm(pos-neg)
        def pool(a):return centered((scaled.T@a)[None])[0]
        turns.append(pool(z));sham.append(pool(np.roll(z,len(z)//2,axis=0)))
    bins=np.stack(bins)
    seq=np.linspace(-1,1,8)
    change=np.column_stack((np.einsum('ntd,t->nd',bins,seq)/np.sum(seq**2),bins.std(1),np.diff(bins,axis=1).std(1)))
    return dict(voice_change=change,speech_sign=np.stack(turns),sham=np.stack(sham))
def transfer(d,e,lab,te,ref,m,a,b):
    z={};n=len(lab);t=m.sum(1);truth=lab[:,FOCUS]
    r=centered(truth-pr(centers(truth),truth.sum(1)))
    # Recenter the held views to the source with the other CMDC group.
    u=d['voice_change'];v=e['voice_change']
    zt=v[te]-v[ref].mean(0)+u.mean(0)
    K=unit_gram(np.vstack([u,zt]),np.arange(n),np.arange(n,n+len(te)))
    z['voice_change']=pr(m+K[n:]@solve(K[:n]+16*np.eye(n),r,assume_a='pos'),t)
    for k in ('speech_sign','sham'):
        p=d[k];raw=(p-p.mean(0)).reshape(n*3,-1)
        sd=raw.std(0).clip(1.e-6);x=raw/sd;dim=x.shape[1]
        beta=solve(x.T@x+64*dim*np.eye(dim),x.T@r.ravel(),assume_a='pos')
        step=(e[k][te]-e[k][ref].mean(0))@(beta/sd)
        z[k+'_shared']=pr(m+step,t)
    model=RelativeProfile.fit(truth,a)
    z['direction_single']=pr(m+model.adjustment(b[te],b[ref]),t)
    return arms(m,z)
def score(cross,adult,x,t,xt):
    n=len(x)
    X=build(cross,np.broadcast_to(t[:,None]/8,(len(t),8)),np.vstack((x,xt)),np.arange(n),np.arange(n,n+len(t)))
    u=cross.sum(1)
    def proposal(a):return posterior(X[np.r_[a,np.arange(n,n+len(t))]]@X[a].T,u[a],adult[a],t)['agree']-t
    delta=proposal(np.arange(n))
    stability=np.mean([proposal(a)*delta>0 for a,_ in KFold(5,shuffle=True,random_state=42).split(u)],axis=0)
    val=t+delta*stability
    check(t,val)
    return val
def main():
    with np.load(W/'cmdc_residual_cache_local.npz') as f:data=dict(f)
    ids=np.r_[data['ids'],data['refs']]
    mod=prepare(data)
    pid,lab,*_=get_inputs('original')
    d=measurements(pid);e=cn_audio(ids)
    a=inputs(pid,vectors=False)['single'];b=inputs(ids,'target',False)['single']
    def cue(z):return .5*(z.f['matched']+z.f['balanced']).sum(-1)
    x=cue(features('source',pid));v=cue(features('target',ids))
    cross=inner_items()
    parts=[];detail=[];total=[];comparisons=[]
    ga=np.arange(43);gb=np.arange(43,76)
    rng=np.random.default_rng(2260)
    y,_=targets(data)
    for tag,mode,te,ref in [('TAV43','TAV',ga,gb),('T43','T',ga,gb),('T33','T',gb,ga)]:
        base,raw=predict(data,mod,mode,te,ref,np.ones((1,len(ref)))/len(ref));t=raw[0]
        with np.load(PREV/('cn_'+tag+'.npz')) as f:
            np.testing.assert_allclose(base['personal'][0],f['full_personal'],rtol=0,atol=1e-8)
            m=f['template'][:,TARGET];previous=f['capacity_duet'][:,TARGET]
        bank=transfer(d,e,lab,te,ref,m,a,b)
        updated=score(cross,lab.sum(1),x,t,v[te]-v[ref].mean(0)+x.mean(0))
        y3=y[te][:,FOCUS];actual=y[te].sum(1)
        ix=rng.integers(len(te),size=(9999,len(te)))
        for k,p in bank.items():
            err=p-y3
            parts.append(dict(group=tag,n=len(te),arm=k,mse=np.mean(err**2),mae=abs(err).mean(),
                ccc=macro_ccc(y3,p[None]),max_subtotal_diff=abs(p.sum(1)-m.sum(1)).max()))
            if k!='assigned':
                gain=(err**2-(bank['assigned']-y3)**2).mean(1)
                lo,hi=qci(gain[ix].mean(1))
                comparisons.append(dict(group=tag,n=len(te),ref=k,gain=gain.mean(),low95=lo,high95=hi))
        for j,col in enumerate(FOCUS):
            a0=m[:,j]-y3[:,j];a1=bank['assigned'][:,j]-y3[:,j]
            gain=a0**2-a1**2;lo,hi=qci(gain[ix].mean(1))
            detail.append(dict(group=tag,item=col+1,template=(a0**2).mean(),assigned=(a1**2).mean(),
                              gain=gain.mean(),low95=lo,high95=hi,mae_gain=(abs(a0)-abs(a1)).mean()))
        mid=(actual>=10)&(actual<=14)
        diff=abs(t-actual)-abs(updated-actual)
        lo,hi=qci(diff[ix].mean(1))
        new_cc=ccc_across_rows(actual,updated);old_cc=ccc_across_rows(actual,t)
        lc,hc=qci(ccc_across_rows(actual[ix],updated[ix])-ccc_across_rows(actual[ix],t[ix]))
        total.append(dict(group=tag,n=len(te),mae=abs(t-actual).mean(),updated_mae=abs(updated-actual).mean(),gain=diff.mean(),low95=lo,high95=hi,
          ccc=old_cc,updated_ccc=new_cc,ccc_gain=new_cc-old_cc,ccc_low95=lc,ccc_high95=hc,changed=sum(abs(t-updated)>1e-8),
          middle_n=sum(mid),middle_better=sum(diff[mid]>1e-8),middle_worse=sum(diff[mid]< -1.e-8)))
    save(parts,'表308_CMDC回答级语音适配_三项冻结复核')
    save(detail,'表309_CMDC兴趣疲劳注意力逐项核查')
    save(comparisons,'表310_CMDC三项个人增益与时间错位对照')
    save(total,'表311_CMDC保护式总分更新_固定参照组敏感性')
    print(pd.DataFrame(detail).round(5).to_string(index=False))
    print(pd.DataFrame(total).iloc[:,[0,2,3,7,8,12,13,14,15]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):main()

