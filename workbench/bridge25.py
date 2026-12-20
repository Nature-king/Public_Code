"""Development-only replication. Preserve strong corroboration. Veto unsupported residuals for low-risk cases.
Approximate fatigue pairs apply to training only. Evaluation continues to require exact equality.
"""
from rank25 import *
from spread25 import design
from influence25 import measure
from interval23 import absolute_loss
def score25(d,f,v,new):
    a,aux,k=design(f,v);u=f.u;dlt=new-u
    certain=(f.v24-u)*dlt>0
    result={}
    for key in ['old','response','video','text']:
        prob=distrib(k[key],f)
        ma=absolute_loss(prob)(u)-absolute_loss(prob)(new)
        co=dlt*(prob.sum(1)-a.mu-a.c*((u+new)*.5-a.mu))
        result[key]=np.minimum(ma,co/a.sd)
    r=np.stack(list(result.values()),1)
    majority=(r>0).sum(1)>=3
    votes=(r>0).sum(1)>=2
    return dict(primary=u,previous=f.v24,model=new,strict=u+certain*dlt,
        majority=u+dlt*majority,backup=u+dlt*(certain|majority),two=u+dlt*(certain|votes),
        robust=u+dlt*(certain|(np.median(r,1)>0)),partial=u+np.where(certain,dlt,np.clip(dlt,-.5,.5)*votes),
        external=u+dlt*(certain|((r[:,1:]>0).sum(1)>=2)))
def near(f,e,auto,old,logs,tag):
    y=f.y;t=y.sum(1);s=y[:,2];a=y[:,3];models={}
    m=f.m;z=fastproj(m+x_axis(old['no_sleep']-m,'ia'),m.sum(1))
    base=old['model']
    inputs=[embedding(f,e[key]) for key in ['impact','aud']]
    feat=[(x@x.T,b@x.T) for x,b in inputs]
    targets=a-t/8.
    for label,condition in [('score',True),('shared',s[:,None]==s[None]),('nonsleep',True)]:
        val=t if label!='nonsleep' else t-s
        diff=abs(val[:,None]-val[None,:])
        i,j=np.where((auto[:,None]==auto[None,:])&condition&(diff<=2)&(a[:,None]>a[None,:]))
        w=1./(1+diff[i,j])
        deg=np.bincount(np.r_[i,j],weights=np.r_[w,w],minlength=len(t))
        w=.5*(w/deg[i]+w/deg[j])
        L=np.diag(np.bincount(np.r_[i,j],weights=np.r_[w,w],minlength=len(t)))
        L[i,j]-=w;L[j,i]-=w
        np.testing.assert_allclose(L.sum(1),0.,atol=1.e-9)
        sub=(auto[i])
        logs.append(dict(stage=tag,rep=f.rep,fold=f.num,key=label,pairs=len(i),auto_pairs=sub.sum(),
                    effective_automatic=len(np.unique(np.r_[i[sub],j[sub]])),same_sleep=(sub&(s[i]==s[j])).sum()))
        # Pairwise least squares of the fatigue contrast, adjusting for the expected 1/8 share of total.
        ans=np.mean([H@np.linalg.solve(L@K+16*np.eye(len(a)),L@targets) for K,H in feat],axis=0)
        step=np.outer(ans,[-.5,1.,-.5])
        def put(key,b):models[key]=fastproj(b,m.sum(1))
        put(label,z+step);put(label+'_reverse',z-step)
        put(label+'_add',base+step)
        put(label+'_veto',np.where((ans*(base[:,1]-z[:,1])>=0)[:,None],base,z))
    return dict(model=base,template=m,**models)
def run():
    scores=[];bands=[];deletions=[];rankings=[];matches=[];logs=[]
    v=views('dev');e=episodes('dev')
    for tag in DEV:
        d=dev(tag)
        with np.load(S/f'total_{tag}.npz') as f:a=f['model']
        b=stack_output(d,lambda f:score25(d,f,v,a[f.rep,f.row]))
        scores.append(screen(d,b));np.savez_compressed(S/f'devbridge_{tag}.npz',**b)
        for mode,g in groups24(d):
            for k in b:
                if k=='primary':continue
                t,_,q=measure(d,b,mode,g,k,'primary');deletions.extend(t);bands.extend(q)
        with np.load(S/f'profile_{tag}.npz') as f:z=dict(f)
        h=stack_output(d,lambda f:near(f,e,d.pid[f.tr]>=600,{k:w[f.rep,f.row] for k,w in z.items()},logs,tag))
        rankings.append(metrics24(d,h))
        np.savez_compressed(S/f'devpair_{tag}.npz',**h)
        for f in d.folds:
            y=d.y[f.te];auto=d.pid[f.te]>=600
            for condition in ['total','sleep']:
                ix=exact_pairs(y.sum(1),f.s,auto,3.,groups=None if condition=='total' else y[:,2])
                if not len(ix):continue
                for mode,sel in groups24(d):
                    p=ix[sel[f.row][ix[:,0]]]
                    if not len(p):continue
                    preds={k:a[f.rep,f.row] for k,a in h.items()}
                    contrasts=[(k,'template',k) for k in h if k!='template']
                    matches+=stage_pairs(tag+'_'+mode+'_'+condition,f.rep,f.num,f.te,y,f.s,auto,preds,contrasts,pairs=p)
    tab=pd.concat(scores)
    for i,(t,desc) in enumerate(zip([tab,bands,deletions,pd.concat(rankings),sum_swaps(matches),logs],
        ['多视角总分收益复核','多视角条件收益分段复核','多视角总分任意删一至两人','扩大训练配对的疲劳分配及反向对照','扩大训练配对后严格同分疲劳互换','疲劳近邻训练的自动访谈覆盖']),463):
        save(t,f'表{i}_仅开发集的'+desc)
    print(tab.query('stage=="extra" and mode=="auto"').iloc[:,[2,8,9,10,11,12,14,15,17,19]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
