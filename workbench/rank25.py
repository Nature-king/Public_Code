"""Post-evaluation development-only analysis. Fit pairwise fatigue rankings in matched training strata.
No official outcomes or examples are used. Compare the supervised ranking with the locked allocation.
"""
from core25 import *
from scipy.optimize import minimize
from scipy.special import expit
def embedding(f,v):
    left=v[f.tr];right=v[f.te];scale=left.std(0).clip(1.e-6)
    x=np.clip((left-left.mean(0))/scale,-4.,4.)
    z=np.clip((right-left.mean(0))/scale,-4.,4.)
    x,z=residual(x,nuisance(f.tr,f.y,'basic'),z)
    x,z=projfit(x,z,f.pred,f.u)
    r=np.sqrt(np.mean(np.sum(x*x,axis=1))).clip(1.e-5)
    return x/r,z/r
def rank(f,x,z,auto,sleep):
    y=f.y[:,3];t=f.y.sum(1)
    sel=(t[:,None]==t[None])&(auto[:,None]==auto[None])&(y[:,None]>y[None])
    if sleep:sel&=f.y[:,None,2]==f.y[None,:,2]
    i,j=np.where(sel)
    deg=np.bincount(np.r_[i,j],minlength=len(t))
    # Half of each participant's unit of weight to each end of a pair.
    w=.5*(1./deg[i]+1./deg[j])
    G=x@x.T
    val,v=np.linalg.eigh(G);root=np.sqrt(val.clip(1.e-9))
    h=v*root;B=h[i]-h[j]
    def risk(a):
        logits=B@a
        return np.logaddexp(0.,-logits)@w+2*(a@a),4*a-B.T@(w*expit(-logits))
    out=minimize(risk,np.zeros(len(t)),jac=True,method='L-BFGS-B',options={'ftol':1e-12})
    assert out.success
    b=z@(x.T@(v@(out.x/root)))
    return b,len(i),int((deg>0).sum()),int(auto[i].sum())
def train(d,log):
    e=episodes('dev')
    with np.load(S/f'profile_{d.stage}.npz') as z:cache=dict(z)
    def predict(f):
        blocks=[embedding(f,e[k]) for k in ['impact','aud']]
        trainmode=d.pid[f.tr]>=600
        m=f.m;l=m.sum(1)
        q={k:a[f.rep,f.row] for k,a in cache.items()}
        axis=np.array([-.5,1.,-.5])
        # Keep the previous interest-attention contrast and use only training-fitted ranks for F.
        base=fastproj(m+x_axis(q['no_sleep']-m,'ia'),l)
        pred={}
        for name,sleep in [('total',False),('sleep',True)]:
            a=[]
            for x,z in blocks:
                v,n,p,sub=rank(f,x,z,trainmode,sleep)
                a.append(v)
            log.append(dict(stage=d.stage,rep=f.rep,fold=f.num,training=len(f.tr),policy=name,comparisons=n,persons=p,automatic_pairs=sub))
            pred[name]=np.mean(a,axis=0)
            pred[name+'_consensus']=np.where(a[0]*a[1]>0,pred[name],0.)
        pred['both']=(pred['total']+pred['sleep'])/2.
        pred['both_consensus']=np.where(pred['sleep']*pred['total']>0,pred['both'],0.)
        a={'model':q['model'],'template':m,'base':base,'no_sleep':q['no_sleep']}
        for k,z in pred.items():
            # Conversion of rank contrast to a bounded item displacement. No validation-derived scale.
            increment=.25*np.tanh(z)[:,None]*axis
            a[k]=fastproj(base+increment,l)
            a[k+'_reverse']=fastproj(base-increment,l)
            a[k+'_mix']=.5*(a[k]+q['model'])
        return a
    return stack_output(d,predict)
def run():
    logs=[];tabs=[];pairs=[];cis=[]
    for tag in DEV:
        d=dev(tag);z=train(d,logs)
        tabs.append(metrics24(d,z))
        np.savez_compressed(S/f'devrank_{tag}.npz',**z)
        for f in d.folds:
            preds={k:t[f.rep,f.row] for k,t in z.items()}
            y=d.y[f.te];auto=d.pid[f.te]>=600
            for condition in ['total','sleep']:
                ix=exact_pairs(y.sum(1),f.s,auto,3.,groups=None if condition=='total' else y[:,2])
                if not len(ix):continue
                for mode,sel in groups24(d):
                    p=ix[sel[f.row][ix[:,0]]]
                    if not len(p):continue
                    contrasts=[(k,'template',k) for k in z if k not in ['base','template']]
                    pairs+=stage_pairs(tag+'_'+mode+'_'+condition,f.rep,f.num,f.te,y,f.s,auto,preds,contrasts,pairs=p)
        for key in ('total','sleep','both','both_mix','model'):
            sub=dict(model=z[key],template=z['template'],old=z['model'],neutral=z['base'])
            cis.extend(dict(arm=key,**r) for r in individual(d,sub) if r['target']=='fatigue')
    q=pd.concat(tabs);p=sum_swaps(pairs)
    save(q,'表459_仅开发集的等分受访者疲劳排序与反向训练对照')
    save(p,'表460_仅开发集的成对排序同分和同睡眠等幅互换')
    save(logs,'表461_每折排序实际可训练的同分人数与配对数')
    save(cis,'表462_仅开发集的排序疲劳配对区间和去人敏感性')
    print(q.query('stage=="extra" and mode=="auto" and arm in ("total","sleep","both","model","both_mix")')[['arm','F','F_mae','I','A','F_wins','F_mae_wins']].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
