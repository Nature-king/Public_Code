"""Paired evaluation after the choice in person20_protocol.md. Write aggregates only."""
from person20_fit import inner,Allocator
from person20_model import kernel_inputs,mean_profile,Shared
from person20_locked import PersonalProfile,project
from person20_semantics import pools
from person20_orthogonal import Specific
from profile19_model import RelativeProfile
from profile19_study import O,W,get_inputs,load_folds,group_rows,macro_ccc,ccc_across_rows
from profile19_all_donors import Donors
from comparisons import match_projected,exact_pairs
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd

def save(data,tag):
    pd.DataFrame(data).to_csv(O/(tag+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10f')

def cache_metrics(tag,y,z):
    t=y.sum(1)
    true=z['original'].sum(2)
    rows=[];effects=[];by=[];band=[]
    a=z['personal']
    base=np.square(a-y)
    idx=np.arange(8)
    rng=np.random.default_rng(200124)
    weights=rng.multinomial(len(y),np.ones(len(y))/len(y),size=19999)/len(y)
    def ccc_draw(p):
        # Aggregate sufficient statistics at participant level for fast paired draws.
        nrep,n,k=p.shape
        w=weights[:4999]
        def m(v):return (w@v.transpose(1,0,2).reshape(n,-1)).reshape(len(w),-1,k)
        prod=m(y[None,:,:])*m(p)
        return (2*(m(y*p)-prod)/(m(y[None,:,:]**2)+m(p*p)-2*prod)).mean((1,2))
    cc=ccc_draw(a)
    for key,p in z.items():
        total=p.sum(2)
        assert np.isfinite(p).all() and p.min()>=-1e-9 and p.max()<=3+1e-9
        np.testing.assert_allclose(total,true,rtol=0,atol=1e-8)
        err=np.square(p-y)
        mae=np.abs(p-y)
        rows.append(dict(group=tag,arm=key,n=len(t),repeats=len(p),mse=err.mean(),mae=mae.mean(),item_ccc=macro_ccc(y,p),
                total_MAE=abs(total-t).mean(),total_RMSE=np.sqrt(np.square(total-t).mean(1)).mean(),
                total_CCC=ccc_across_rows(t,total).mean(),max_sum_difference=abs(total-true).max()))
        for g,use in [('0-9',t<10),('10-14',(t>=10)&(t<15)),('15-24',t>=15)]:
            band.append(dict(group=tag,arm=key,band=g,n=sum(use),mse=err[:,use].mean(),mae=mae[:,use].mean(),
                    total_MAE=abs(total[:,use]-t[use]).mean()))
        if key=='personal':continue
        for metric,diff in [('MSE',err-base),('MAE',mae-abs(a-y)),('MSE_other7',(err-base)[:,:,idx!=2])]:
            gain=diff.mean(2);unit=gain.mean(0)
            lo,hi=np.quantile(weights@unit,[.025,.975])
            effects.append(dict(group=tag,ref=key,metric=metric,n=len(t),repeats=len(p),positive_repeats=sum(gain.mean(1)>1e-9),
                gain=unit.mean(),low95=lo,high95=hi,better=sum(unit>1e-9),worse=sum(unit< -1e-9),draws=len(weights),
                drop_one_min=(unit.sum()-unit.max())/(len(t)-1)))
        lo,hi=np.quantile(cc-ccc_draw(p),[.025,.975])
        effects.append(dict(group=tag,ref=key,metric='item_CCC',n=len(t),repeats=len(p),
                    gain=macro_ccc(y,a)-macro_ccc(y,p),low95=lo,high95=hi,draws=len(cc)))
        for j in idx:
            for mode,mask in [('only',idx==j),('exclude',idx!=j)]:
                g=(err-base)[:,:,mask].mean((0,2))
                lo,hi=np.quantile(weights@g,[.025,.975])
                by.append(dict(group=tag,ref=key,item=j+1,mode=mode,n=len(t),gain=g.mean(),low95=lo,high95=hi))
    return rows,effects,by,band

class Assignment:
    def __init__(self):
        self.pool={name:Donors() for name in ['entire','local','semantic']}
        self.disjoint={}
    def add(self,group,seed,y,form,score,tot,bank,anchor):
        pairs=exact_pairs(y.sum(1),score,form,3.)
        for typ,base in [('entire',bank['template']),('local',anchor),('semantic',bank['no_semantics'])]:
            # Intervention on the realized projected change, preserving the recipient total.
            d=bank['personal']-base
            self.pool[typ].add(group,seed,y,form,base,d,tot,score,3.)
            if len(pairs):
                i,j=pairs.ravel(),pairs[:,::-1].ravel()
                wrong=project(base[i]+d[j],tot[i])
                actual,peer,_=match_projected(base[i],bank['personal'][i],wrong)
                g=(np.square(peer-y[i])-np.square(actual-y[i])).reshape(len(pairs),-1).mean(1)
                self.disjoint.setdefault((group,seed,typ),[]).extend(g)
    def finish(self):
        a=[];b=[]
        for name,p in self.pool.items():a.append(p.summary().assign(part=name))
        for (group,seed,typ),v in self.disjoint.items():
            z=np.array(v)
            draws=np.random.default_rng(19123).integers(len(v),size=(19999,len(v)))
            lo,hi=np.quantile(z[draws].mean(1),[.025,.975])
            b.append(dict(group=group,seed=seed,part=typ,pairs=len(v),gain=z.mean(),low95=lo,high95=hi,
                          better=sum(z>1e-9),worse=sum(z< -1e-9)))
        return pd.concat(a,ignore_index=True),b

def evaluate(tag,assignment):
    pid,y,sig,_=get_inputs(tag)
    ids=group_rows(tag,pid)
    x=kernel_inputs('source',pid)['weighted']
    vec=pools('source',pid)['confident']
    z={};weights=[]
    for i,(seed,tr,te,inside,s,u,q,b,w) in enumerate(load_folds(tag,pid)):
        assert tr.max()<218 and not np.intersect1d(tr,te).size
        cv=inner(tag,seed,i,tr,inside)
        main=PersonalProfile.fit(y[tr],cv,x[tr],vec[tr])
        m,g,loc,sem=main.components(q,x[te],vec[te])
        p=main.predict(q,x[te],vec[te])
        spec=Specific.train(y[tr],cv,x[tr])
        _,typical,d,r=spec.components(q,x[te])
        refit=Allocator.train(y[tr],cv,x[tr,:,:0])
        anchor=project(m+g,u)
        bank={'personal':p,'original':q,'template':m,'shrink75':m*.75+q*.25,
              'relative19':RelativeProfile.fit(y[tr],sig[tr]).predict(u,sig[te]),
              'usual':project(m+typical,u),'no_semantics':project(m+g+loc,u),'retained_only':anchor,
              'refit_no_added_local':refit.predict(q,x[te,:,:0]),
              'tied':PersonalProfile.fit(y[tr],cv,x[tr],vec[tr],mode='tied').predict(q,x[te],vec[te]),
              'no_original_detail':project(project(m+loc,u)+sem,u),
              'score_detrended':project(m+d+r,u)}
        assignment.add(tag,seed,y[te],pid[te]>=600,s,u,bank,anchor)
        for method,v in bank.items():
            arr=z.setdefault(method,{}).setdefault(seed,np.full_like(y,np.nan))
            assert np.isnan(arr[te]).all()
            arr[te]=v
        weights.append(dict(group=tag,seed=seed,fold=i%5,**{f'item{k+1}':v for k,v in enumerate(main.first.global_weight)},
                            **{f'local{k+1}':v for k,v in enumerate(main.first.slope)}))
    data={k:np.stack(list(v.values()))[:,ids] for k,v in z.items()}
    result=cache_metrics(tag,y[ids],data)
    df=pd.DataFrame(result[0]).set_index('arm')
    old=pd.read_csv(next(O.glob('表219_*')))
    for k,other in [('template','template'),('original','old'),('shrink75','shrink75'),('relative19','relative')]:
        ref=old.query('group==@tag and method==@other').iloc[0]
        np.testing.assert_allclose(df.loc[k,['mse','mae','item_ccc']].to_numpy(float),[ref.mse,ref.mae,ref.item_ccc],rtol=0,atol=1e-8)
    if tag=='original':
        ref=pd.read_csv(next(O.glob('表233_*'))).query('arm=="pooled_confident_64"').iloc[0]
        np.testing.assert_allclose(df.loc['personal','mse'],ref.mse,rtol=0,atol=1e-8)
    print(tag,df.loc[['template','shrink75','personal','refit_no_added_local'],['mse','mae','item_ccc','total_MAE','total_CCC']].round(5).to_string(),flush=True)
    return *result,weights

def run():
    part=Assignment()
    data=[evaluate(tag,part) for tag in ['original','extra','interview','official']]
    for i,name in enumerate(['表234_固定总分的个人条目预测_指标','表235_个人条目预测_按人配对区间与去睡眠项',
            '表236_个人条目预测_单项贡献及逐项删除','表237_个人条目预测_分数人群核查','表238_个人条目模型_训练权重']):
        save([v for record in data for v in record[i]],name)
    a,b=part.finish()
    save(a,'表239_个人条目预测_同分全部对象等幅互换')
    save(b,'表240_个人条目预测_同分不重复互换')

if __name__=='__main__':
    with threadpool_limits(limits=2):run()
