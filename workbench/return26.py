"""Replay CMDC reference policy unchanged in the development protocol, with inner OOF training predictions."""
from cost26 import *
def rebuild(d,z):
    assert d.stage in ['original','extra']
    a=study(d,z);b=study2(d,z,a)
    base=b['none'];t=base.sum(-1)
    q=featurebank(d.stage)
    def current(f):
        u=base[f.rep,f.row]
        s=estimates(lookup(f,q))
        np.testing.assert_array_equal(f.y,d.Y[f.tr]);assert not np.intersect1d(f.tr,f.te).size
        out=allocate(u,.25*s['sham'][1,:,1],f.y,f.cv)
        extra=allocate(u,.25*s['matched'][1,:,1],f.y,f.cv)
        out.update(guarded_local=extra['guarded'])
        return out
    candidates=stack_output(d,current)
    out={**candidates,'previous':b['previous'],'separate':b['separate'],'reference7':b['sham'],'whole':b['combined']}
    for k,x in out.items():
        if k!='previous':checkitems(x,t)
        checkscore(d,x.sum(-1))
    return out
def run():
    ht=[];it=[];ci=[];de=[]
    for stage in ('original','extra'):
        d,z=raw(stage)
        out=rebuild(d,z)
        np.savez_compressed(T/f'return_{stage}.npz',**out)
        for name,g in groups24(d):
            y=d.Y[g];n=len(y);ix=np.arange(n)[:,None]
            pos={k:v[:,g].mean(0) for k,v in out.items()}
            rng=np.random.default_rng(260877)
            w=rng.multinomial(n,np.ones(n)/n,9999)/n
            def boot(y,p):
                corr=lambda Y,X:2*(w@(X*Y)-(w@X)*(w@Y))/(w@(Y**2+X**2)-2*(w@X)*(w@Y)).clip(1e-9)
                return np.stack([corr(y,p).mean(1),corr(y[:,3],p[:,3]),-w@abs(y[:,3]-p[:,3]),-w@((y[:,3]-p[:,3])**2),-w@abs(y-p).mean(1),-w@((y-p)**2).mean(1)])
            v=boot(y,pos['guarded'])
            for k,p in pos.items():
                delta=(pos['kept']-y)**2-(p-y)**2
                rec=dict(stage=stage,mode=name,n=n,arm=k)
                ht.append(dict(**rec,**met(y,p),item_mae=abs(p-y).mean(),item_mse=((p-y)**2).mean(),other=delta[:,R4].mean(),
                          gain_F=delta[:,3].mean(),changed=(abs(p[:,3]-pos['kept'][:,3])>EPS).sum()))
                for i in range(8):
                    it.append(dict(**rec,item=i+1,mse_gain=delta[:,i].mean(),mae_gain=abs(y[:,i]-pos['kept'][:,i]).mean()-abs(y[:,i]-p[:,i]).mean(),
                          ccc_gain=cc(y[:,i],p[:,i])-cc(y[:,i],pos['kept'][:,i])))
                scores=boot(y,p)
                for j,label in enumerate(['item_ccc','F_ccc','F_mae','F_mse','item_mae','item_mse']):
                    low,high=np.quantile(v[j]-scores[j],[.025,.975]);ci.append(dict(**rec,metric=label,lo=low,hi=high))
                b=pos['previous'];t=y.sum(1)
                m,c=deleted(t,p.sum(1)[None],b.sum(1)[None],ix)
                diffs=[deleted(y[:,i],p[:,i][None],b[:,i][None],ix)[1] for i in range(8)]
                item=np.mean(diffs,axis=0);f=diffs[3]
                de.append(dict(**rec,min_MAE=m.min(),min_CCC=c.min(),min_item=item.min(),min_F=f.min(),
                          three=((m>EPS)&(c>EPS)&(item>EPS)).sum(),four=((m>EPS)&(c>EPS)&(item>EPS)&(f>EPS)).sum()))
    for i,(lst,name) in enumerate(zip([ht,it,ci,de],['整体与疲劳','逐项代价','相对各对照的区间','相对第24轮删一人']),552):save(lst,'表'+str(i)+'_中文分配规则回到英文开发的'+name)
    print(pd.DataFrame(ht).query('stage=="extra" and mode=="all" and arm in ["previous","guarded","separate","kept","reference7"]').round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
