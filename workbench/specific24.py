"""Separate supervision for residual fatigue. No official endpoint in this programme.
Fixed subtotal, remove sleep and severity from training responses with exact strata.
At inference, no sleep-derived score is added to the fatigue contrast.
"""
from profile24 import *
from evidence24 import individual,swaps,sum_swaps
from transfer24 import fixed_data
def residual_matrix(y,mode):
    m=y.sum(1).astype(int);s=y[:,2].astype(int);n=len(y)
    if mode=='t':return contrast_matrix(y,'matched')
    if mode=='ts':m=4*m+s
    if mode=='other':m=m-s-y[:,3].astype(int)
    z=np.eye(100)[m]
    if mode=='partial':z=np.column_stack([z,np.eye(4)[s]])
    return np.eye(n)-z@np.linalg.pinv(z)
def sleepfree(f,v,x,t=None,z=None,ref=None):
    # Direct fatigue prediction has no predicted-sleep input. Keep the observed total fixed.
    D=deltas(f,v,x,t,z,ref)
    I=x_axis(D.p-f.m,'ia')+.5*(D.react+D.align)
    Q={k:residual_matrix(f.y,k) for k in ['t','ts','partial','other']}
    head=f.y[:,3]-.5*(f.y[:,0]+f.y[:,6])
    labels=np.column_stack([head,f.y[:,3]])
    def fit(j):
        a=x[j][f.tr];h=x[j] if z is None else z[j]
        b=h[f.te];c=h[ref] if ref is not None else a
        A=np.clip((a-a.mean(0))/a.std(0).clip(1.e-6),-4,4)
        B=np.clip((b-c.mean(0))/a.std(0).clip(1.e-6),-4,4)
        if A.shape[1]>40:A,B=residual(A,nuisance(f.tr,f.y,'basic'),B)
        # Same model capacity as the locked text and speech residual.
        A,B=projfit(A,B,f.pred,f.u)
        pen=16*(A*A).sum()/len(A)
        out={}
        for k,q in Q.items():
            a=q@A
            y=q@labels
            if k=='ts':
                assert np.max(abs(q@f.y[:,2]))<1.e-8
                assert np.max(abs(q@f.y.sum(1)))<1.e-8
            v=B@(a.T@solve(a@a.T+np.eye(len(a))*pen,y,assume_a='pos'))
            out[k]=.5*(v[:,0]*2/3+v[:,1])
        return out
    features={key:fit(key) for key in ['all_content','all_stance','low']}
    def make(a):return fastproj(a,f.m.sum(1))
    anchors=f.m+I
    out={'template':f.m,'balance':make(anchors),'previous':f.last}
    for k in Q:
        a,b,c=[v[k] for v in features.values()]
        for nm,g in [('language',.5*(a+b)),('voice',c),('joint',(a+b+c)/3)]:
            vec=g[:,None]*np.array([-.5,1.,-.5])
            out[k+'_'+nm]=make(anchors+vec)
            out[k+'_'+nm+'_reverse']=make(anchors-vec)
    return out
def run():
    tabs=[];a=[];sw=[]
    for stage in ['original','interview','extra']:
        d=data(stage);v=pool_features('dev');x=blocks24(v)
        b=stack_output(d,lambda f:sleepfree(f,v,x))
        np.savez_compressed(R/f'specific_{stage}.npz',**b)
        tabs.append(metrics24(d,b))
        # Evaluate one conditional contrast plus a negative control matched in amplitude.
        h=dict(template=d.template,model=b['ts_joint'],no_resid=b['balance'],reverse=b['ts_joint_reverse'],ordinary=b['t_joint'])
        a.extend(individual(d,h))
        from swap23 import stage_pairs
        for f in d.folds:
            v0={k:val[f.rep,f.row] for k,val in h.items()}
            sw.extend(stage_pairs(stage,f.rep,f.num,f.te,d.y[f.te],f.s,d.pid[f.te]>=600,v0,
                      [('model','template','full'),('model','no_resid','direct'),('ordinary','no_resid','total')]))
    tab=pd.concat(tabs)
    save(tab,'表412_训练同分同睡眠时只靠直接访谈线索的补充验证')
    save(a,'表413_剔除睡眠共变后受访者配对误差的区间')
    save(sum_swaps(sw),'表414_同分同睡眠训练后的同分等幅归属')
    print(tab.query("arm=='ts_joint'").iloc[:,[0,1,5,6,7,8,9,12,13]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
