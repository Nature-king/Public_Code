"""Entropy-based reconciliation of four ordered score masses. Total held fixed, fatigue allocated separately."""
from balance26 import *
L=np.arange(4,dtype=float)
def expmean(logq,t):
    p=logq+t[...,None]*L
    s=np.exp(p-p.max(-1,keepdims=True))
    return (s@L)/s.sum(-1)
def inverse(logq,y):
    lo=np.full_like(y,-32.);hi=-lo
    for _ in range(36):
        m=(lo+hi)*.5
        b=expmean(logq,m)<y
        lo=np.where(b,m,lo);hi=np.where(b,hi,m)
    return (lo+hi)*.5
def center(logq,theta,need):
    lo=np.full_like(need,-96.);hi=-lo
    for _ in range(39):
        m=(lo+hi)*.5
        small=expmean(logq,theta+m[:,None]).sum(-1)<need
        lo=np.where(small,m,lo);hi=np.where(small,hi,m)
    return expmean(logq,theta+((lo+hi)*.5)[:,None])
def tilt(f,p,t,select=None):
    x=f.cv[:,OTH];y=f.y[:,OTH].astype(float);h=p[:,OTH]
    ll=np.log(np.stack([(y==i).sum(0)+.5 for i in L],1))
    a=inverse(ll,h)
    np.testing.assert_allclose(expmean(ll,a),h,rtol=0,atol=1.e-8)
    r=y.std(0)/x.std(0).clip(.15);r=r.clip(.70,2.50)
    b=inverse(ll,y.mean(0))
    c=inverse(ll,x.mean(0))
    # Use the training label variability and fitted conditional sensitivity only.
    f0=x-x.mean(0);g=y-y.mean(0)
    slope=((f0*g).sum(0)+20)/((f0*f0).sum(0)+20)
    expected=np.sqrt(np.maximum(.2,slope*r))
    variants={'half':a+.5*(r-1)*(a-b),'scaled':b+r*(a-b),
        'center':b+r*(a-c),'conditional':b+expected*(a-c),'soft':b+np.sqrt(r)*(a-b),
        'natural':1.25*a,'global':b+1.25*(a-b)}
    out={}
    for key,z in variants.items():
        if select is not None and select!=key:continue
        v=p.copy()
        v[:,OTH]=center(ll,z,t-p[:,3])
        checkitems(v,t)
        out[key]=v
    return out
def compare():
    rows=[]
    for tag in ['original','interview']:
        d=bind(tag);h=hints(tag)
        def one(f):
            y0={k:v[f.rep,f.row] for k,v in h.items()}
            p=align(f,y0)['same_direction']
            z=tilt(f,p,f.u26)
            cal=calibration(f,y0,p,f.u26)
            z.update({k:cal[k] for k in ['raw','scale_half','scale','variance_half']})
            return z
        z=stack_output(d,one)
        rows.append(compare26(d,z,z['raw']))
    q=pd.concat(rows);save(q,'表497_固定总分和疲劳后有序概率分布校准与线性缩放')
    print(q.query('mode=="auto"').sort_values('item_gain',ascending=False).iloc[:5,[4,17,18,19]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):compare()
