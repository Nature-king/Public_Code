"""Conditioning on a shared sum can distort correlations. Quantify sensitivity.
All associations below are descriptive. No questionnaire outcome enters an estimator.
"""
from test24 import *
from nestedcn23 import target_data
def effects(tag,y):
    s=y[:,2];f=y[:,3];t=y.sum(1);u=t-s-f;n=len(y)
    out=[]
    for kind,stat in [('raw',t*0),('total',t),('total_bins',t//3),('other_six',u),('other_bins',u//3)]:
        z=np.eye(25)[stat.astype(int)]
        def part(w):
            # Residual correlations from weighted within-block sums of products.
            sw=w@z;ds=(w*s)@z;df=(w*f)@z
            def xy(a,b,c,d):return w@(a*b)-((c*d)/sw.clip(1.)).sum(1)
            return xy(s,f,ds,df)/np.sqrt(xy(s,s,ds,ds)*xy(f,f,df,df)).clip(1.e-8)
        a=part(np.ones((1,n)))[0];loo=part(1.-np.eye(n))
        out.append(dict(sample=tag,n=n,condition=kind,correlation=a,unique_strata=(z.sum(0)>0).sum(),
           singleton_strata=(z.sum(0)==1).sum(),remainder_df=n-(z.sum(0)>0).sum(),loo_lo=loo.min(),loo_hi=loo.max()))
    return out
def run():
    d=data('original')
    z=[]
    for k,y in [('manual188',d.Y[~d.auto]),('automatic30',d.Y[d.auto]),('retrospective56',full_results('official')[0].Y),('CMDC76',target_data().labels)]:
        z+=effects(k,y)
    save(z,'表420_睡眠疲劳相关对固定总分和固定其余六项的敏感性')
    print(pd.DataFrame(z).query('condition=="total"').round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
