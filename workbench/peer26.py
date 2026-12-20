"""After the retrospective evaluation. Development only. Each companion predictor excludes the same participant.
Report both single-run evaluation and equal-budget comparisons. Never mix automatic holdout and CV protocols."""
from evaluate26 import *
from types import SimpleNamespace
def build(d,z):
    assert d.stage in ('extra','original') and d.reps in (3,10)
    for f in d.folds:
        assert not np.intersect1d(f.tr,f.te).size
        np.testing.assert_array_equal(f.te,d.idx[f.row])
    def peers(x):return (x.sum(0,keepdims=True)-x)/(len(x)-1)
    ref=z['previous'];prev=ref.sum(2)
    y=z['primary'].sum(2);u=z['combined'].sum(2)
    p=z['no_calibration'];q=z['combined']
    v=z['no_gate']
    # A second opinion is supplied only by other fitted models that did not train on this person.
    mid=peers(prev);diff=mid-prev
    support=np.sign(np.clip(prev,10,14)-prev)
    step=diff*support
    # Estimate the consistency of a difference across peer models, excluding the current model.
    pos=peers(prev**2)-mid**2
    sd=np.sqrt(pos.clip(0))
    agree=peers((z['r25'].sum(2)-y))
    # One-sided trust region and a conservative smaller adjustment when uncertainty is high.
    def bound(v):return protected(v,y,prev)
    anchors={'original':y,'previous':prev,'locked':u,'later':z['later'].sum(2),
       'plain_peer':bound(mid),'half_peer':bound((prev+mid)/2),
       'agreement':bound(prev+support*np.maximum(0,step-sd)),
       'clipped':bound(prev+np.clip(diff,-1.,1.)),
       'augment':bound(u+.5*np.clip(mid-u,-1.,1.)),
       'support':bound(u+np.where(support*agree>0,.5*np.clip(mid-u,-1.,1.),0.)),
       'pooled':bound(.5*(u+mid))}
    out={}
    for k,t in anchors.items():
        if k not in ['original','previous','locked','later']:checkscore(d,t)
    # Utility controls use the same companion models and clip to exactly the same safe intervals.
    for k,t in anchors.items():
        out[k]=fastproj(ref,t)
    out.update(original=z['primary'],previous=z['previous'],locked=z['combined'],later=z['later'])
    # Ordinary shrinkage shares item information and the same protected total.
    for name in ['half_peer','pooled','support','agreement','augment']:
        target=anchors[name]
        center=.5*(q+peers(q))
        old=.5*(ref+peers(ref))
        # Preactivation sign agreement uses companion predictions, never item labels.
        fat=np.where((q[:,:,3]-v[:,:,3])*(peers(q[:,:,3])-v[:,:,3])>=0,.5*(q[:,:,3]+v[:,:,3]),v[:,:,3])
        for policy,base in [('previous',old),('average',center),('current',q)]:
            out[name+'_'+policy]=fastproj(base,target)
        stable=.5*(p+q)
        stable[:,:,3]=fat
        a=.5*stable+.5*peers(stable)
        out[name+'_stable']=fixed(a,target)
    for k,pred in out.items():
        assert np.isfinite(pred).all() and pred.min()>=-EPS and pred.max()<=3+EPS
        if k not in ['original']:checkscore(d,pred.sum(-1))
    return out
def score(d,q,how):
    m=d.Y.sum(1);rows=[]
    for mode,sel in groups24(d):
        y=d.Y[sel];t=m[sel];n=len(y);mask=(t>=10)&(t<=14)
        def stats(a):
            x=a[:,sel];s=x.sum(2)
            c=np.stack([cc(y[:,j],x[:,:,j]) for j in range(8)],1)
            return dict(mae=abs(s-t).mean(),ccc=cc(t,s).mean(),items=c.mean(),F=c[:,3].mean(),F_mae=abs(x[:,:,3]-y[:,3]).mean(),
                        middle=abs(t[mask]-s[:,mask]).mean(),mse=np.mean((x-y)**2))
        for k,a in q.items():
            ev=stats(a);s=a[:,sel].sum(2)
            for ref in ('original','previous','locked','half_peer_previous'):
                b=q[ref][:,sel].sum(2)
                g=abs(b-t)-abs(s-t);avg=g.mean(0)
                rm,rc=deleted(t,s,b,np.arange(n)[:,None])
                v=stats(q[ref]);ic=np.mean([deleted(y[:,i],a[:,sel,i],q[ref][:,sel,i],np.arange(n)[:,None])[1] for i in range(8)],axis=0)
                rows.append(dict(stage=d.stage,mode=mode,n=n,method=k,how=how,ref=ref,**ev,
                    mae_gain=v['mae']-ev['mae'],ccc_gain=ev['ccc']-v['ccc'],item_gain=ev['items']-v['items'],F_gain=ev['F']-v['F'],
                    loo_mae=rm.min(),loo_ccc=rc.min(),loo_item=ic.min(),loo_both=sum((rm>EPS)&(rc>EPS)),loo_three=sum((rm>EPS)&(rc>EPS)&(ic>EPS)),
                    benefit=sum(avg>EPS),loss=sum(avg< -EPS),changed01=(abs(b-s).mean(0)>.1).sum(),
                    max_share=avg.max()/max(avg.clip(0).sum(),EPS) if avg.max()>EPS else 0.,mid_loss=(g[:,mask]<-EPS).sum(),
                    outside=g[:,~mask].mean(),low=g[:,t<=4].mean()))
    return rows
def run():
    rows=[];checks=[]
    for tag in ('original','extra'):
        d,z=raw(tag);reg=build(d,z)
        np.savez_compressed(T/(tag+'_peer.npz'),**reg)
        rows+=score(d,reg,'per_run')
        pooled={k:p.mean(0,keepdims=True) for k,p in reg.items()}
        rows+=score(d,pooled,'averaged')
        for k,p in pooled.items():
            for ref in ['original','previous']:
                u=pooled[ref].sum(2)
                reg0=np.stack([abs(p.sum(2)-v)-abs(u-v) for v in range(10,15)],0)
                checks.append(dict(stage=tag,method=k,ref=ref,violations=(reg0.max(0)>EPS).sum(),largest=reg0.max()))
    a=pd.DataFrame(rows)
    save(a,'表522_仅开发集的重复交叉拟合融合及等算力对照')
    save(checks,'表523_平均预测相对两套旧方案的中间组保护边界')
    print(a.query('stage=="extra" and how=="per_run" and mode=="all" and ref=="previous" and method in ("half_peer_previous","pooled_stable","augment_stable","locked","pooled_average")')[['method','mae_gain','ccc_gain','item_gain','F_gain','loo_mae','loo_ccc','benefit','loss','mid_loss']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
