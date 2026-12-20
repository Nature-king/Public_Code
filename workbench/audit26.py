"""Secondary diagnostics. No changes to official predictions. Respect overlapping pairs and repeated measures."""
from evaluate26 import *
from brief23 import row
from scipy.stats import binomtest
def aggregate(x,w,g):
    values,index=np.unique(g,return_inverse=True)
    add=np.bincount(index,weights=x*w);mass=np.bincount(index,weights=w)
    rng=np.random.default_rng(260034)
    boot=rng.integers(0,len(values),(9999,len(values)))
    l,h=np.quantile(add[boot].sum(1)/mass[boot].sum(1),[.025,.975])
    if len(values)>1:
        delete=(add.sum()-add)/(mass.sum()-mass)
    else:delete=np.array([np.nan])
    d=np.zeros(1)
    for z in add:d=np.r_[d+z,d-z]
    return dict(groups=len(values),gain=add.sum()/mass.sum(),low=l,high=h,group_min=delete.min(),group_max=delete.max(),
             positive=sum(add>EPS),negative=sum(add< -EPS),delete_positive=sum(delete>EPS),
             signflip_p=(abs(d)>=abs(add.sum())-1.e-10).mean(),effective=(abs(add).sum()**2)/max(1.e-13,add@add))
def official(d,b):
    y=d.Y;t=y.sum(1);s=d.folds[0].s;F=y[:,3];sleep=y[:,2];rows=[]
    assert len(d.folds)==1
    np.testing.assert_array_equal(d.folds[0].row,np.arange(len(y)))
    for cap in (3,24):
        for name,filt in [('total',True),('sleep',sleep[:,None]==sleep)]:
            edge=(abs(s[:,None]-s)<=cap)&(t[:,None]==t)&(~np.eye(len(t),dtype=bool))&filt
            for test,mask in [('all',edge),('different',edge&(F[:,None]!=F))]:
                i,j=np.where(mask);count=mask.sum(1)
                if not len(i):continue
                weight=1./count[i]
                for m,ref,k in [('model','template','full'),('model','no_resid','added'),('prior','template','r24'),
                        ('r25','template','r25'),('model','no_sleep','sleep'),('sham','no_resid','context'),('no_resid','template','mix')]:
                    v=b[ref][0];p=b[m][0]
                    alt=fastproj(v[i]+(p-v)[j],v[i].sum(1))
                    a,h,_=match_projected(v[i],p[i],alt)
                    for how,l,r0 in [('equal_size',a,h),('as_observed',p[i],alt)]:
                        for loss,g in [('mse',(r0[:,1]-F[i])**2-(l[:,1]-F[i])**2),('mae',abs(r0[:,1]-F[i])-abs(l[:,1]-F[i]))]:
                            rec=aggregate(g,weight,t[i])
                            if k in ['added','full','r24','r25'] and how=='equal_size' and loss=='mse':
                                target=row(513,condition=name,caliper=cap,part=test,arm=m,ref=ref)
                                np.testing.assert_allclose(rec['gain'],target.F,atol=1e-8)
                            rows.append(dict(condition=name,caliper=cap,subset=test,arm=k,comparison=how,loss=loss,n=len(np.unique(i)),pairs=len(i)//2,**rec))
    return rows
def influence(d,z):
    a=z['combined'];rows=[];bands=[]
    for mode,select in groups24(d):
        y=d.Y[select,3];n=len(y)
        grp=d.Y[select].sum(1);p=a[:,select,3]
        rng=np.random.default_rng(260045)
        w=rng.multinomial(n,np.ones(n)/n,9999)/n
        def corr(x):
            v=w@x.T;ab=(w@y)[:,None]*v
            return (2*(w@(x*y).T-ab)/np.maximum(w@(x*x+y*y).T-2*ab,1e-10)).mean(1)
        cc0=corr(p)
        for key in ['no_gate','no_calibration','profile','previous','r25','primary','no_new','sham','old_profile']:
            u=z[key][:,select,3];g=abs(u-y)-abs(p-y);mse=(u-y)**2-(p-y)**2
            ma,c=deleted(y,p,u,np.arange(n)[:,None]);ab=g.mean(0)
            for col,v,boot,omit in [('MAE',g.mean(),w@ab,ma),('MSE',mse.mean(),w@mse.mean(0),(mse.mean(0).sum()-mse.mean(0))/(n-1)),
                                           ('CCC',np.mean(cc(y,p)-cc(y,u)),cc0-corr(u),c)]:
                lo,hi=np.quantile(boot,[.025,.975])
                rows.append(dict(stage=d.stage,mode=mode,n=n,repeats=len(p),control=key,metric=col,gain=v,lower=lo,upper=hi,
                     delete_min=omit.min(),delete_max=omit.max(),loo_positive=sum(omit>EPS),helped=sum(ab>EPS),harmed=sum(ab< -EPS),
                     same=sum(abs(ab)<=EPS),sign_p=binomtest(int(sum(ab>EPS)),int(sum(abs(ab)>EPS))).pvalue if sum(abs(ab)>EPS) else 1.))
            if key in ['no_gate','previous','no_new']:
                for l,h in [(0,4),(5,9),(10,14),(15,24)]:
                    t=(grp>=l)&(grp<=h)
                    if not t.any():continue
                    s=g[:,t]
                    bands.append(dict(stage=d.stage,mode=mode,ref=key,low=l,high=h,n=t.sum(),times=s.size,
                        F_gain=s.mean(),F_saved=mse[:,t].mean(),wins=(s>EPS).sum(),losses=(s< -EPS).sum(),ties=(abs(s)<=EPS).sum()))
    return rows,bands
def triple(d,z):
    out=[]
    for mode,g in groups24(d):
        y=d.Y[g]
        def calc(p):
            h=p[:,g];t=h.sum(2)
            return np.c_[-abs(t-y.sum(1)).mean(1),cc(y.sum(1),t),np.mean([cc(y[:,j],h[:,:,j]) for j in range(8)],0),cc(y[:,3],h[:,:,3])]
        for k in ['previous','primary','later','r25']:
            a=calc(z['combined'])-calc(z[k])
            for j,x in enumerate(a):
                out.append(dict(stage=d.stage,mode=mode,n=g.sum(),repeat=j,ref=k,MAE=x[0],CCC=x[1],items=x[2],F=x[3],
                              both=int(np.all(x[:2]>EPS)),three=int(np.all(x[:3]>EPS)),four=int(np.all(x>EPS))))
    return out
def run():
    tables=[[],[],[]]
    for stage in ['official',*DEV]:
        d,b,z=at(stage)
        if stage=='official':
            a=official(d,b)
            save(a,'表518_全部同分搭档按总分值整组删除和重抽')
        for h,q in zip(tables,[*influence(d,z),triple(d,z)]):h.extend(q)
    for i,(name,q) in enumerate(zip(['疲劳逐项移除重抽及删人结果','方向检查按分组的疲劳得失','同一重复内总分和条目改善'],tables),519):save(q,'表'+str(i)+'_'+name)
    print(pd.DataFrame(a).query('arm=="added" and comparison=="equal_size" and loss=="mse" and subset=="all"').iloc[:,[0,1,6,8,9,10,11,12,16,17]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
