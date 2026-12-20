"""Separate between-symptom comovement from evidence provided by an individual interview.
No true item is an input at inference. All learned slopes use only the outer training set.
"""
from base24 import *
from person20_fit import centers
def projfit(xa,xb,sa,sb):
    def features24(t):return np.column_stack([np.ones(len(t)),t,*[np.maximum(t-j,0.) for j in (5,10,15)]])
    a,b=features24(sa),features24(sb)
    coef=np.linalg.pinv(a)@xa
    return xa-a@coef, xb-b@coef
def sleepviews(f):
    v=fastproj(centers(f.y),f.pred);m=scorecenters(f.u,f.y.mean(0))
    xa=f.cv-v;xb=f.q-m
    a,b=projfit(xa,xb,f.pred,f.u)
    return xa,xb,a,b
def slope(a,b,reg=.0):
    return (a@b)/(a@a*(1.+reg)+1.e-8)
def effects(f):
    R0=contrast_matrix(f.y,'matched')
    obs=R0@f.y;gap=obs[:,3]-obs[:,0];center=obs[:,3]-.5*(obs[:,0]+obs[:,6])
    xa,xb,a,b=sleepviews(f)
    # Positive gap moves the fixed I/F subtotal towards fatigue.
    x=xb[:,2];s=b[:,2];p=f.ref[:,2]-scorecenters(f.u,f.y.mean(0))[:,2]
    h=R0@a[:,2]
    old=difference(f.last);start=difference(f.m)
    out={'template':f.m,'prior':f.last,'gap_zero':pair(f.last,start)}
    shifts={'simple':x*slope(obs[:,2],gap),'personal':p*slope(obs[:,2],gap),
       'oof':x*slope(R0@xa[:,2],gap),'sleep':s*slope(h,gap),
       'sleep_shrink':s*slope(h,gap,1.),'sleep_fixed':.5*x,
       'reverse':-s*slope(h,gap),'same_prediction':s*slope(a[:,2],f.y[:,3]-f.y[:,0]),
       'fatigue':s*2*slope(h,obs[:,3]),'motor':b[:,7]*slope(R0@a[:,7],gap),
       'profile':p*slope(h,gap,1.)}
    for k,v in shifts.items():
        out[k]=pair(f.last,start-v)
        if k in ('simple','oof','sleep','sleep_shrink','fatigue'):
            out[k+'_blend']=pair(f.last,.5*(old+start-v))
            out[k+'_plus']=pair(f.last,old-v)
    for name,dx in [('actual',x*slope(obs[:,2],center)),('three',s*slope(h,center)),('three_half',s*slope(h,center,1.))]:
        for arm,prior in [('template',f.m),('new',f.last)]:
            out[name+'_'+arm]=fastproj(prior+dx[:,None]*np.array([-1.,2.,-1.])/3.,prior.sum(1))
    return out
def inspect(d):
    bank=stack_output(d,effects)
    np.savez_compressed(R/f'sleep_{d.stage}.npz',**bank)
    return metrics24(d,bank)
def run():
    q=pd.concat([inspect(data(tag)) for tag in ['original','interview']])
    save(q,'表387_自动访谈疲劳的睡眠条件化开发对照')
    z=q.query("mode=='all'").pivot(index='arm',columns='stage',values=['F','F_mae','I','A','three'])
    print(z.round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
