"""Constrained contrasts with an independent direction for anhedonia and concentration."""
from sleep24 import *
from match23 import train
def acoustic(f,v,t=None,ref=None):
    if t is None:t=v
    d=train(v,t,f.tr,f.te,f.y,ref,keys=['L4center-rich-phq'])['L4center-rich-phq']
    return pair(f.prior,.5*(difference(f.prior)+difference(f.m)+d))
def transfer_f(p,delta,i):
    # i=0 protects anhedonia; i=1 protects concentration.
    a=np.array([-i,1.,i-1.])
    low=np.maximum(-p[:,1],np.maximum((p[:,0]-3.)/max(i,1e-12),(p[:,2]-3.)/max(1-i,1e-12)))
    high=np.minimum(3.-p[:,1],np.minimum(p[:,0]/max(i,1e-12),p[:,2]/max(1-i,1e-12)))
    if i==0:low=np.maximum(-p[:,1],p[:,2]-3);high=np.minimum(3.-p[:,1],p[:,2])
    if i==1:low=np.maximum(-p[:,1],p[:,0]-3);high=np.minimum(3.-p[:,1],p[:,0])
    return p+np.clip(delta,low,high)[:,None]*a
def basis(f):
    H=contrast_matrix(f.y,'matched');obs=H@f.y
    _,_,a,b=sleepviews(f)
    h=H@a[:,2];s=b[:,2]
    y=obs[:,FOCUS];Y=y-y.mean(1,keepdims=True)
    return NS(H=H,s=s,h=h,obs=obs,Y=Y,sy=s[:,None]*slope(h,Y),a=a,b=b)
def fit_axes(f,v):
    w=basis(f);A=acoustic(f,v);out=dict(contrast=A)
    for name,p in [('template',f.m),('old',f.last),('inter',A)]:
        def add(dx):return fastproj(p+dx,p.sum(1))
        for m,i in [('keep_i',0.),('equal',.5),('keep_a',1.)]:
            a=np.array([-i,1.,i-1.])
            h=w.s*slope(w.h,w.Y@a)/(a@a)
            out[name+'_'+m]=transfer_f(p,h,i)
            out[name+'_'+m+'_half']=transfer_f(p,h/2,i)
        out[name+'_learn']=add(w.sy)
        out[name+'_learn_half']=add(.5*w.sy)
        for k,sel in [('somatic',[2,4,7]),('mental',[2,1,5]),('all',range(8))]:
            x=w.H@w.a[:,sel];z=w.b[:,sel];K=x.T@x
            b=solve(K+np.trace(K)/len(K)*np.eye(len(K)),x.T@w.Y,assume_a='pos')
            out[name+'_'+k]=add(z@b)
    return out
def tab24(bank,name):
    a=pd.concat(bank)
    save(a,name)
    z=a.query("mode=='all'").pivot(index='arm',columns='stage',values=['F','F_mae','I','A','three'])
    q=z[(z.iloc[:,:8].min(axis=1)>0)]
    print('fully positive',len(q))
    print(z.sort_values(('three','interview'),ascending=False).iloc[:6].round(4).to_string())
def run():
    tabs=[]
    for stage in ['original','interview']:
        d=data(stage)
        b=stack_output(d,lambda f:fit_axes(f,pool_features('dev')))
        with np.load(C/f'symptoms_{stage}.npz') as u:np.testing.assert_allclose(b['contrast'],u['contrast_blend'],atol=1e-8)
        np.savez_compressed(R/f'axes_{stage}.npz',**b)
        tabs.append(metrics24(d,b))
    tab24(tabs,'表388_睡眠与疲劳协变的三项分配和受保护条目')
if __name__=='__main__':
    with threadpool_limits(1):run()
