"""Frozen profile after tables 386–390 (before extra splits and 56 test).
Average two bounded predictions, with and without direct daytime residuals.
"""
from fusion24 import *
RULE='mixed-both-half-prior'
def frozen_profile(f,v,x,t=None,z=None,ref=None):
    D=deltas(f,v,x,t,z,ref)
    a=profile(f,D,RULE,True);m=a['model'];a['unshrunk']=m
    for k in ('model','reverse'):
        a[k]=.5*(a[k]+a['no_resid'])
    a['no_sleep']=.5*(a['no_sleep']+fastproj(D.p+.5*(D.align+D.react),f.m.sum(1)))
    a['flip_sleep']=.5*(a['flip_sleep']+fastproj(D.p-.5*D.s+.5*(D.align+D.react),f.m.sum(1)))
    a['no_ia']=.5*(a['no_ia']+a['sleep_only'])
    a['no_acoustics']=.5*(a['no_acoustics']+fastproj(f.m+.5*D.s+.5*(D.align+D.react),f.m.sum(1)))
    # Isolate the information unique to each direct channel, no rescaling of others.
    for n in ('txt','dirn','snd'):
        a['omit_'+n]=.5*(a['no_resid']+fastproj(D.p+.5*(D.s+D.align+D.react)
            +(D.txt+D.dirn+D.snd-getattr(D,n))/3.,f.m.sum(1)))
    return a
def evaluate(tag):
    d=data(tag);v=pool_features('dev');x=blocks24(v)
    b=stack_output(d,lambda f:frozen_profile(f,v,x))
    if tag!='extra':
        with np.load(R/f'fusion_{tag}.npz') as q:np.testing.assert_allclose(b['model'],.5*(q[RULE]+q['sleep-both-half-prior']),atol=1.e-9)
    np.savez_compressed(R/f'profile_{tag}.npz',**b)
    return metrics24(d,b)
if __name__=='__main__':
    with threadpool_limits(1):
        q=pd.concat([evaluate(k) for k in DEV])
        save(q,'表391_冻结疲劳分配三次开发十次追加与自动访谈留出')
        print(q.query("arm=='model'").iloc[:,[0,1,5,6,7,8,9,10,12,13,14]].round(5).to_string(index=False))
