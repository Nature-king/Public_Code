"""Protected fusion and component controls, identical for development and retrospective prediction."""
from tilt26 import *
from test24 import endpoints
def direct(f,p,t):
    v=tilt(f,p,t)
    return np.where(f.auto[:,None],v['center'],v['conditional'])
def allocation(f,h):
    t=f.u26;b=f.b
    r=align(f,h)
    def use(r):return np.where(f.auto[:,None],r['same_direction'],r['damped'])
    def done(q):return direct(f,q,t)
    pre=use(r)
    p=eight(f,b['model'])
    out=dict(combined=done(pre),no_calibration=pre,ordinary=r['ordinary'],no_gate=done(r['ordinary']),
          fix_f=done(r['protected']),raw_profile=p,score_only=fastproj(eight(f,b['prior']),t),
          profile=direct(f,p,f.u),raw_primary=fastproj(f.q,t))
    for name,key in [('no_new','no_resid'),('sham','sham'),('old_profile','prior'),('template','template')]:
        q={**b,'model':b[key]}
        out[name]=done(use(align(f,h,profiles=q)))
    for name,u in [('old_total',f.v24),('later_total',f.z25)]:
        out[name]=direct(f,use(align(f,h,total=u)),u)
    # Full profile, with linear calibration at the same total and fatigue for comparison.
    out['linear']=calibration(f,h,pre,t)['scale_half']
    out['no_total']=direct(f,p,f.u)
    proposal=r['ordinary'][:,3]-p[:,3]
    opposing=proposal*(b['model'][:,1]-b['template'][:,1])<=0
    intended=p[:,3]+np.where(opposing,0,proposal)
    allowed=np.clip(intended,np.maximum(t-21.,0.),np.minimum(t,3.))
    np.testing.assert_allclose(out['combined'][f.auto,3],allowed[f.auto],rtol=0,atol=1.e-7)
    np.testing.assert_allclose(pre[:,3],out['combined'][:,3],rtol=0,atol=1.e-8)
    for k,x in out.items():
        target={'old_total':f.v24,'later_total':f.z25,'raw_profile':f.u,'profile':f.u,'no_total':f.u}.get(k,t)
        checkitems(x,target)
    del out['no_total']
    return out
def arms26(tag):
    d=bind(tag);h=hints(tag)
    out=stack_output(d,lambda f:allocation(f,{k:x[f.rep,f.row] for k,x in h.items()}))
    out.update(primary=d.orig,previous=d.later['previous'],r25=d.later['locked'],later=d.later['combined'])
    np.savez_compressed(T/f'endpoints_{tag}.npz',**out)
    return d,out
def raw(tag):
    d=bind(tag)
    with np.load(T/f'endpoints_{tag}.npz') as a:return d,dict(a)
def per_arm(d,z):
    rows=[]
    for mode,m in groups24(d):
        a=z['combined'][:,m];y=d.Y[m]
        def gains(p):
            h=abs(y-p)-abs(y-a)
            v=(y-p)**2-(y-a)**2
            cc=np.array([ccc(y[:,j],a[:,:,j])-ccc(y[:,j],p[:,:,j]) for j in range(8)]).T
            return h,v,cc
        for lab,u in z.items():
            p=u[:,m];h,v,c=gains(p)
            rows.append(dict(stage=d.stage,mode=mode,n=m.sum(),reps=len(a),ref=lab,
             F_MAE=h[:,:,3].mean(),F_MSE=v[:,:,3].mean(),F_CCC=c[:,3].mean(),other_MAE=h[:,:,OTH].mean(),
             other_MSE=v[:,:,OTH].mean(),other_CCC=c[:,OTH].mean(),item_ccc=c.mean(),F_changed=np.sum(abs(p[:,:,3]-a[:,:,3])>EPS),
             F_helped=(h[:,:,3]>EPS).sum(),F_harmed=(h[:,:,3]<-EPS).sum(),F_unchanged=(abs(h[:,:,3])<=EPS).sum(),
             item_mae=h.mean(),item_mse=v.mean()))
    return rows
def run():
    tabs=[[] for i in range(5)]
    for tag in DEV:
        d,v=arms26(tag)
        for a,b in zip(tabs,(*endpoints(d,v),per_arm(d,v))):a.extend(b)
    for j,(q,name) in enumerate(zip(tabs,['总分和八项整体结果','按分数段的个体保护','各症状变化','总分和八项重抽区间','方向门及概率校准的代价分解']),500):
        save(q,f'表{j}_融合开发及追加切分的'+name)
    print(pd.DataFrame(tabs[0]).query("arm=='combined'").iloc[:,[0,1,5,7,9,10,12,13]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
