"""Retrospective evaluation of the preserved prediction with paired checks. No search."""
from freeze26 import verify,PRED
from final26 import *
from test24 import full_results
from comparisons import match_projected
from influence25 import measure
def at(tag):
    if tag!='official':
        d,z=raw(tag)
        return d,d.full26,z
    verify()
    with np.load(PRED) as f:
        z={k:f[k][None] for k in f.files if not k.startswith('ab_')}
        b={k[3:]:f[k][None] for k in f.files if k.startswith('ab_')}
    d,_,p=full_results('official')
    np.testing.assert_allclose(z['previous'],p['combined'],atol=1.e-8)
    np.testing.assert_allclose(z['primary'],p['primary'],atol=1.e-8)
    np.testing.assert_allclose(b['template'],d.template,atol=1.e-8)
    return d,b,z
def partners(d,b):
    y=d.Y;t=y.sum(1);F=y[:,3];s=np.zeros(len(y));o=y[:,2]
    for f in d.folds:s[f.row]=f.s
    def avg(mask,val):
        q=mask.sum(1);ix=q>0
        return ((mask*val).sum(1)[ix]/q[ix]).mean() if ix.any() else np.nan
    rows=[]
    for cap in [3,24]:
        for kind,condition in [('total',True),('sleep',o[:,None]==o)]:
            m=(t[:,None]==t)&condition&(abs(s[:,None]-s)<=cap)&(~np.eye(len(t),dtype=bool))
            for part,edges in [('all',m),('different',m&(F[:,None]!=F))]:
                i,j=np.where(edges)
                if not len(i):continue
                for key,ref in [('model','template'),('model','no_resid'),('prior','template'),('r25','template'),('sham','template')]:
                    base=b[ref][0];p=b[key][0];u=(p-base)[j]+base[i]
                    a,h,_=match_projected(base[i],p[i],fastproj(u,base[i].sum(1)))
                    err=np.zeros_like(m,float);err[i,j]=(h[:,1]-F[i])**2-(a[:,1]-F[i])**2
                    kept=[]
                    for k in np.unique(i):
                        cl=edges.copy();cl[k,:]=cl[:,k]=False
                        kept.append(avg(cl,err))
                    rows.append(dict(stage=d.stage,condition=kind,caliper=cap,part=part,arm=key,ref=ref,people=len(np.unique(i)),relations=len(i)//2,
                         F=avg(edges,err),lo=np.nanmin(kept) if np.isfinite(kept).any() else np.nan,hi=np.nanmax(kept) if np.isfinite(kept).any() else np.nan,
                         loo_positive=(np.array(kept)>EPS).sum()))
    return rows
def retention(d,z):
    tables=[[],[],[],[]];y0=d.Y.sum(1)
    for mode,g in groups24(d):
        y=y0[g];Y=d.Y[g]
        total={k:x.sum(2) for k,x in z.items()}
        for lab,ref in [('combined','previous'),('combined','primary'),('combined','later'),('previous','primary')]:
            a,b=total[lab][:,g],total[ref][:,g]
            c,d1,h=measure(d,total,mode,g,lab,ref)
            for u,w in zip(tables,[c,d1,h]):u.extend(w)
            mt=(y>=10)&(y<=14)
            if ref in ('previous','primary'):assert (abs(a[:,mt]-y[mt])<=abs(b[:,mt]-y[mt])+EPS).all()
            ix0=np.arange(len(y));pairs=np.stack(np.triu_indices(len(y),1),axis=1)
            for name,ix in [('one',ix0[:,None]),('two',pairs),('middle',ix0[mt][None])]:
                ma,cc0=deleted(y,a,b,ix)
                ci=np.mean([deleted(Y[:,j],z[lab][:,g,j],z[ref][:,g,j],ix)[1] for j in range(8)],0)
                assert np.isfinite(ci).all()
                tables[-1].append(dict(stage=d.stage,mode=mode,arm=lab,ref=ref,drop=name,n=len(y),removed=ix.shape[1],tests=len(ma),
                   both=sum((ma>EPS)&(cc0>EPS)),three=sum((ma>EPS)&(cc0>EPS)&(ci>EPS)),worst_mae=ma.min(),worst_ccc=cc0.min(),worst_item=ci.min()))
    return tables
def run():
    d,b,z=at('official')
    rows=endpoints(d,z)
    for i,(q,name) in enumerate(zip([*rows,per_arm(d,z),metrics24(d,b),individual(d,b),sum_swaps(matched(d,b)),partners(d,b)],
         ['固定组合与逐项移除','总分按实测分数组','八症状评价及误差','与原稿和第24轮配对区间','总分和疲劳协调消融','固定小计疲劳修正','疲劳修正配对区间','严格同分等幅证据互换','可重叠全部搭档与逐人删除']),505):
        save(q,f'表{i}_融合官方回顾的'+name)
    print(pd.DataFrame(rows[0]).iloc[:,[4,5,6,7,9,10,12,18,19]].round(6).to_string(index=False),flush=True)
    tables=[[] for i in range(4)]
    for tag in ('official',*DEV):
        d,b,z=at(tag)
        for a,q in zip(tables,retention(d,z)):a.extend(q)
    for i,(q,name) in enumerate(zip(tables,['删人后的总分变化范围','受益份额与集中度','各分数段贡献分解','三指标任意删一人两人及中间组']),514):save(q,f'表{i}_融合对照的'+name)
if __name__=='__main__':
    with threadpool_limits(1):run()
