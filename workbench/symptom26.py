"""Fusion of the fatigue estimate from the same-person contrasts and the previous item models."""
from base26 import *
from channels26 import load
from specific24 import residual_matrix
from sleep24 import projfit
from swap23 import stage_pairs
from comparisons import exact_pairs
from evidence24 import sum_swaps
from partners24 import donors
KEYS=('energy','expression','meaning','polarity','stress','sham','course','progress','topic','tempo','function')
def fit(f,v,t=None,ref=None):
    cond={k:residual_matrix(f.y,k) for k in ('t','ts')}
    A=f.y[:,SUB];sym=A-A.mean(1,keepdims=True)
    Y=.5*(sym+A)
    ans={}
    for k in KEYS:
        xa=v[k][f.tr];xb=v[k][f.te] if t is None else t[k][f.te]
        a=xa.mean(0);b=a if t is None else t[k][ref].mean(0)
        sd=xa.std(0).clip(.0001)
        x,z=((p-c)/sd for p,c in ((xa,a),(xb,b)))
        x=np.clip(x,-4,4);z=np.clip(z,-4,4)
        if x.shape[1]>30:x,z=residual(x,nuisance(f.tr,f.y,'basic'),z)
        x,z=projfit(x,z,f.pred,f.u)
        reg=max(16*np.mean(np.sum(x*x,axis=1)),1.e-6)
        h=[]
        for nm,R0 in cond.items():
            m=R0@x
            q=solve(m@m.T+reg*np.eye(len(m)),R0@Y,assume_a='pos')
            h.append(z@(m.T@q))
        ans[k]=np.stack(h)
    return ans
def estimates(q):
    def fuse(names):return np.mean([q[k] for k in names],axis=0)
    out={'delivery':fuse(['energy','expression']),'meaning':fuse(['meaning','polarity']),
         'course':fuse(['course','progress','topic']),'summary':fuse(['tempo','function']),
         'matched':fuse(['energy','expression','meaning','polarity','stress']),
         'sham':q['sham']}
    out['joint']=(out['matched']+out['course'])/2
    out['interaction']=(q['polarity']+q['stress'])/2
    return out
def featurebank(tag):
    d=data26(tag);path=T/f'conditional_{tag}.npz'
    if path.exists():
        with np.load(path) as file:return dict(file)
    v=load('dev')
    def process(f):return {k:val.transpose(1,0,2) for k,val in fit(f,v).items()}
    bank=stack_output(d,process)
    np.savez_compressed(path,**bank)
    return bank
def lookup(f,b):return {k:v[f.rep,f.row].transpose(1,0,2) for k,v in b.items()}
def move(p,s,share=.5):
    # A fatigue update can only be paid for by the remaining two symptoms.
    t=p.sum(1)
    return fastproj(p+s[:,None]*np.array([-share,1.,share-1]),t)
def merge(f,q):
    estimates0=estimates(q);a=f.a24;b=f.a25
    out=dict(r24=a['model'],r25=b['model'],fixed=b['template'],day=b['no_sleep'],former=f.last,plain=f.prior)
    # Average candidates first, before any total projection.
    out['average']=.5*(f.last+b['model'])
    out['separate']=.5*(f.last+b['no_sleep'])
    return out,estimates0
def proposals(f,q):
    out,signals=merge(f,q)
    for key,raw in signals.items():
        raw=raw[:,:,1]
        for fitname,s in (('matched',raw[1]),('combined',raw.mean(0))):
            for base in ('fixed','r25','day','average'):
                out[base+'_'+key+'_'+fitname]=move(out[base],.5*s)
    return out
def pairs(d,b,keys):
    out=[]
    for f in d.folds:
        y=d.y[f.te];auto=f.auto
        ix=exact_pairs(y.sum(1),f.s,auto,3.)
        if not len(ix):continue
        z={k:h[f.rep,f.row] for k,h in b.items()}
        out+=stage_pairs(d.stage,f.rep,f.num,f.te,y,f.s,auto,z,[(k,'fixed',k) for k in keys],pairs=ix)
    return out
def main():
    tabs=[];swaps=[]
    for tag in ('original','interview'):
        d=data26(tag);h=featurebank(tag)
        b=stack_output(d,lambda f:proposals(f,lookup(f,h)))
        tabs.append(metrics24(d,b))
        swaps+=pairs(d,b,[k for k in b if k!='fixed'])
        np.savez_compressed(T/(tag+'_symptom.npz'),**b)
    a=pd.concat(tabs);save(a,'表484_同一人回答差异与时间特征的疲劳增量')
    sw=pd.DataFrame(swaps).query("comparison=='equal_size'")
    z=sw.groupby(['stage','arm']).agg(F=('gains_f','mean'),avg=('avg_mse_gain','mean'),pairs=('i','size')).reset_index()
    save(z,'表485_同分等幅交换的疲劳增量开发筛选')
    print(floats(a.query("stage=='interview'").sort_values('F',ascending=False).iloc[:5,[4,5,6,7,8]]))
if __name__=='__main__':
    with threadpool_limits(1):main()
