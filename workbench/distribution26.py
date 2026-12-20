"""Estimate a conditional distribution of total errors. Back off from brittle zero-one votes.
The absolute-error gain is integrated over predicted outcomes. Use multiple thresholds jointly,
not the evaluated respondent's real total or item values.
"""
from score26 import *
from interval23 import absolute_loss,distrib
from sklearn.ensemble import ExtraTreesRegressor
from scipy.linalg import eigh
from spread25 import design
def heads(f,level):
    y=f.y.sum(1);p=f.pred;n=len(y)
    a,z,K=design(f,views(level))
    G=kernels(f,level)
    wet=np.mean([G[k] for k in ['window','trajectory','day']],0)
    rich=K['old']+wet
    # Require each modality to predict scores in training units.
    bank={'base':distrib(K['old'],f),'temporal':distrib(rich,f),'speech':distrib(G['signal']+G['trajectory'],f),
        'language':distrib(G['answer']+G['text'],f),'separate':distrib(wet,f)}
    # Out-of-fold initial profile plus principal components fitted on the outer training set.
    sel=np.r_[p,f.u];sub=np.vstack([f.cv,f.q]);b=np.c_[sel,sub,sub[:,3]-sub[:,2],sub.max(1)-sub.min(1)]
    def top(A,m=4):
        d,v=eigh(A[:n],subset_by_index=(n-m,n-1))
        return A@v/np.sqrt(d.clip(1.e-6))
    x=np.column_stack([b,*[top(G[k]) for k in ['trajectory','day','window','signal','answer','text']]])
    labels=(y[:,None]>=np.arange(1,25)).astype(float)
    for typ,B in [('items',b),('flex',x)]:
        clf=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=6,max_features=.7,random_state=26001,n_jobs=1)
        bank[typ]=clf.fit(B[:n],labels).predict(B[n:])
    aux={'semantic':z,'words':regression(G['text'],f,.7),'answers':regression(G['answer'],f,.7),
        'nonverbal':regression(G['signal'],f,.7),'time_hint':regression(wet,f,.7)}
    return {**bank,**aux}
def fuse(f,b):
    p=f.pred;y=f.y.sum(1);u=f.u;c=float(ccc(y,p));mu=y.mean();sd=y.std()
    sg=np.sign(np.clip(u,10,14)-u)
    older=np.abs(f.v24-u);new=abs(f.z25-u)
    references=np.stack([sg*(b[k]-u) for k in ['semantic','words','answers','nonverbal','time_hint']])
    semantics=references[0]
    evidence=np.median(references,axis=0)
    def avg(keys):return np.mean([b[k] for k in keys],axis=0)
    primary=avg(['base','temporal'])
    learned=avg(['items','flex'])
    other=avg(['speech','language','separate'])
    distributions={'content':primary,'mixed':(primary+other)*.5,'trees':learned,'ensemble':.5*primary+.25*(learned+other)}
    out={'r24':f.v24,'later':f.z25}
    for key,g in distributions.items():
        loss=absolute_loss(g)
        # Expected MAE gain and expected CCC surplus at a half-point step.
        a=2*(loss(u)-loss(u+sg*.5))
        c0=sg*(g.sum(1)-mu-c*(u-mu+sg*.25))/sd
        d=np.maximum(0.,.5*(a+c0))
        s1=1.5*np.tanh(2*d)
        s2=1.5*np.tanh(2*np.maximum(0.,np.minimum(a,c0)))
        sh=expit((semantics-2)/.75)
        mh=expit((evidence-2)/.75)
        paired=(references>1.).mean(0)
        rules={'sem':s1*sh,'agree':s1*np.minimum(mh,sh),'voices':s1*paired*mh,
               'dual':s2*mh,'conservative':s2*np.minimum(mh,sh),'support':s2*paired}
        for label,z in rules.items():
            # When the three estimates disagree about the step, limit the additional risk.
            large=np.where(z>=.1,z,0)
            nextstep=np.maximum(new,large)
            out[key+'_'+label]=lock(f,u+sg*nextstep)
        # Separately test giving the previous, very sparse correction less weight.
        z=rules['sem']
        out[key+'_blend']=lock(f,u+sg*np.where(new>.05,.5*new+.5*z,np.where(z>=.2,z*.5,0.)))
    return out
def generate(d):
    path=T/(d.stage+'_heads2.npz')
    if path.exists():
        with np.load(path) as a:v=dict(a)
    else:
        v=stack_output(d,lambda f:heads(f,'dev'))
        np.savez_compressed(path,**v)
    return stack_output(d,lambda f:fuse(f,{k:x[f.rep,f.row] for k,x in v.items()}))
def run():
    rows=[]
    for tag in ['original','interview']:
        d=data26(tag);z=generate(d)
        for x in z.values():checkscore(d,x)
        np.savez_compressed(T/(d.stage+'_dist.npz'),**z)
        rows.append(scorecard(d,z))
    a=pd.concat(rows);save(a,'表489_条件总分概率分布融合与口头及非语言证据复核')
    print(a.query('mode!="manual"').groupby('arm')[['mae_gain','ccc_gain','loo_mae','loo_ccc','helped','outer']].min().sort_values('loo_ccc',ascending=False).head(5).round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
