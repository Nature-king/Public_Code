"""Aggregate paired bootstrap and within-fold donor exchanges."""
from seven21_study import (np,pd,threadpool_limits,save,NEW,metrics,match_projected,pr,J,ccc_across_rows,macro_ccc)
from score21_confirm import MAIN
from edaic_midband_gain import masks
from pathlib import Path
ITEMS=['Interest','Mood','Fatigue','Appetite','Self-worth','Concentration','Psychomotor']
TAGS=['original','extra','interview','official']
def qci(v):return np.nanquantile(v,[.025,.975])
def read(stage):
    with np.load(NEW/('res_'+stage+'.npz')) as f:data=dict(f)
    with np.load(NEW/('soft_'+stage+'.npz')) as f:data.update(dict(f))
    return data.pop('labels'),data.pop('pairs'),data.pop('overlap'),data
def ccc_boot(y,p,w):
    nrep,n,k=p.shape
    def m(v):return (w@v.transpose(1,0,2).reshape(n,-1)).reshape(len(w),-1,k)
    prod=m(y[None,:,:])*m(p)
    return (2*(m(y*p)-prod)/(m(y[None,:,:]**2)+m(p*p)-2*prod)).mean((1,2))

def exchange(stage,y,z,pairs,ass,by,rng):
    if not len(pairs):return
    r,l,h=pairs.T
    for rep in np.unique(r):
        nodes=np.r_[l[rep==r],h[rep==r]]
        assert len(set(nodes))==len(nodes)
    np.testing.assert_array_equal(y[l].sum(1),y[h].sum(1))
    t=y[l].sum(1)
    ii,inv=np.unique(t,return_inverse=True)
    design=np.eye(len(ii))[inv]
    W=rng.multinomial(len(ii),np.ones(len(ii))/len(ii),size=9999)
    candidates=[('all_personal','template','capacity_duet'),('added_only','shrink_only','capacity_duet'),
                ('previous','template','personal')]
    if 'half' in z:candidates.extend([('half_relative','template','half'),('pooled','template','pooled')])
    # Use the same recipients, total, sleep and displacement norm for both assignments.
    a=np.column_stack([l,h]);tr=y[a][:,:,J]
    for label,ref,key in candidates:
        m=z[ref][r[:,None],a]
        own=z[key][r[:,None],a];delta=own-m
        wrong=pr((m+delta[:,::-1]).reshape(-1,7),m.sum(2).ravel()).reshape(m.shape)
        left,right,radius=match_projected(m,own,wrong)
        score=((right-tr)**2-(left-tr)**2).mean((1,2))
        radius=radius.reshape(-1,2).mean(1)
        # Inference cluster is the observed score. Repeated pairs of a person remain together.
        samples=(W@(design.T@score))/(W@design.sum(0))
        lo,hi=qci(samples)
        ass.append(dict(stage=stage,part=label,repeats=len(np.unique(r)),pairs_all_repeats=len(r),
              distinct_people=len(np.unique(a)),distinct_pairs=len(np.unique(np.sort(a,axis=1),axis=0)),clusters=len(ii),
              gain=score.mean(),low95=lo,high95=hi,mean_radius=radius.mean(),
              positive_repeats=sum(score[r==i].mean()>0 for i in np.unique(r))))
        for i in np.unique(r):
            v=score[r==i]
            ix=rng.integers(len(v),size=(4999,len(v)))
            lo,hi=qci(v[ix].mean(1))
            by.append(dict(stage=stage,part=label,repeat=i+1,pairs=len(v),gain=v.mean(),low95=lo,high95=hi,
                            better=sum(v>1e-9),worse=sum(v< -1e-9)))
def study():
    rng=np.random.default_rng(211219)
    rows=[];eff=[];detail=[];band=[];ass=[];by=[];diag=[]
    for stage in TAGS:
        y,pairs,overlap,z=read(stage)
        use=['template','quarter','relative19','personal','shrink_only','soft_duet','capacity','capacity_duet','text_balanced','duet','matched_duet']
        if 'nested' in z:use+=['nested']
        rows.append(metrics(stage,y,{k:z[k] for k in use}))
        n=len(y)
        w=rng.multinomial(n,np.ones(n)/n,size=19999)/n
        p={k:v[:,:,J] for k,v in z.items()}
        t=y[:,J];full=p['capacity_duet']
        main_cc=ccc_boot(t,full,w[:4999])
        for k in use:
            q=p[k];e=q-t
            for name,mask in masks(y.sum(1)).items():
                band.append(dict(stage=stage,arm=k,band=name,n=mask.sum(),mse=(e[:,mask]**2).mean(),
                     mae=abs(e[:,mask]).mean(),ccc=macro_ccc(t[mask],q[:,mask])))
            if k=='capacity_duet':continue
            dif=(q-t)**2-(full-t)**2
            for j,i in enumerate(J):
                d=dif[:,:,j].mean(0)
                lo,hi=qci(w@d)
                detail.append(dict(stage=stage,ref=k,item=i+1,symptom=ITEMS[j],common_slots=overlap[:,j].mean(),
                    mse_ref=(e[:,:,j]**2).mean(),mse=((full[:,:,j]-t[:,j])**2).mean(),gain=d.mean(),
                    low95=lo,high95=hi,mae_gain=(abs(e[:,:,j])-abs(full[:,:,j]-t[:,j])).mean(),
                    positive_repeats=(dif[:,:,j].mean(1)>0).sum()))
            for key,d in [('MSE',dif),('MAE',abs(e)-abs(full-t)),('CCC',None)]:
                if key=='CCC':
                    g=(ccc_across_rows(t.T,full.transpose(0,2,1))-ccc_across_rows(t.T,q.transpose(0,2,1))).mean(1)
                    draws=main_cc-ccc_boot(t,q,w[:4999])
                else:
                    g=d.mean((1,2));draws=w@d.mean((0,2))
                lo,hi=qci(draws)
                eff.append(dict(stage=stage,method='capacity_duet',ref=k,metric=key,n=n,repeats=len(g),
                          gain=g.mean(),low95=lo,high95=hi,positive_repeats=sum(g>1.e-9),draws=len(draws)))
        exchange(stage,y,p,pairs,ass,by,rng)
    for stage in ('TAV43','T43','T33'):
        with np.load(NEW/('cn_'+stage+'.npz')) as f:
            y=f['labels'];pairs=f['pairs'];z={k:f[k][None] for k in f.files if k not in ('labels','pairs') and not k.startswith('full_')}
        with np.load(NEW/('transfer_'+stage+'.npz')) as f:
            for k in ['half','pooled']:z[k]=f[k][None]
        pairs=np.column_stack([np.zeros(len(pairs),int),pairs])
        exchange(stage,y,z,pairs,ass,by,rng)
        for k in ['half','pooled','capacity_duet']:
            for j,i in enumerate(J):
                e=z[k][0,:,j]-y[:,i];control=z['template'][0,:,j]-y[:,i]
                diag.append(dict(group=stage,arm=k,item=i+1,symptom=ITEMS[j],mse=(e**2).mean(),mse_gain=(control**2-e**2).mean(),mae_gain=(abs(control)-abs(e)).mean()))
    save(pd.concat(rows,ignore_index=True),'表259_七项固定总分与睡眠_复核及八项完整结果')
    save(eff,'表260_七项独立增益_受访者配对区间')
    save(detail,'表261_七项独立增益_分症状与检索重合')
    save(band,'表262_七项独立增益_分数组别')
    save(ass,'表263_七项同分等幅互换_按真实总分整组重采样')
    save(by,'表264_七项同分等幅互换_逐次不重复配对')
    save(diag,'表265_中文七项同分修正_分项与模板对照')
    print(pd.DataFrame(eff).query('ref in ["template","shrink_only","personal"] and metric=="MSE"').iloc[:,[0,2,6,7,8,9]].round(6).to_string(index=False))
    print(pd.DataFrame(ass).query('part in ["added_only","half_relative"]').iloc[:,[0,1,3,4,7,8,9]].round(6).to_string(index=False))

def totals():
    rng=np.random.default_rng(191221)
    results=[];output=[];full_results=[]
    for stage in TAGS:
        y,_,_,z=read(stage);n=len(y)
        with np.load(NEW/('margin_'+stage+'.npz')) as f:
            bank=dict(f)
        t=bank.pop('truth')
        np.testing.assert_array_equal(t,y.sum(1))
        np.testing.assert_allclose(bank['primary'],z['personal'].sum(2),rtol=0,atol=1.e-8)
        v=bank[MAIN];w=rng.multinomial(n,np.ones(n)/n,size=19999)/n
        cc=ccc_boot(t[:,None],v[...,None],w[:9999])
        for k,p in bank.items():
            if k==MAIN:continue
            for name,ix in masks(t).items():
                err=abs(p[:,ix]-t[ix])-abs(v[:,ix]-t[ix])
                ww=w if name=='all' else rng.multinomial(ix.sum(),np.ones(ix.sum())/ix.sum(),size=19999)/ix.sum()
                vals=ww@err.mean(0)
                lo,hi=qci(vals)
                results.append(dict(stage=stage,ref=k,band=name,metric='MAE',n=ix.sum(),gain=err.mean(),low95=lo,high95=hi,
                       better=sum(err.mean(0)>1e-9),worse=sum(err.mean(0)<-1e-9),positive_repeats=sum(err.mean(1)>0),draws=len(vals)))
            gain=ccc_across_rows(t,v)-ccc_across_rows(t,p)
            lo,hi=qci(cc-ccc_boot(t[:,None],p[...,None],w[:9999]))
            results.append(dict(stage=stage,ref=k,band='all',metric='CCC',n=n,gain=gain.mean(),low95=lo,high95=hi,
                       positive_repeats=sum(gain>0),draws=len(cc)))
        for arm,p in bank.items():
            for i,u in enumerate(p):
                output.append(dict(stage=stage,arm=arm,repeat=i+1,mae=abs(u-t).mean(),ccc=ccc_across_rows(t,u),
                    **{label:abs(u[ix]-t[ix]).mean() for label,ix in masks(t).items() if label!='all'}))
        with np.load(NEW/('updated_'+stage+'.npz')) as f:updated=f['q']
        # Score-only model fixed before official retrospective check. Report reconciliation as a diagnostic.
        for k,q in [('personal',z['personal']),('capacity_duet',z['capacity_duet']),('paired_reconciled',updated)]:
            full_results.append(dict(stage=stage,arm=k,n=len(y),mse=np.mean((q-y)**2),mae=np.mean(abs(q-y)),ccc=macro_ccc(y,q),
                total_MAE=np.mean(abs(q.sum(2)-t)),total_CCC=ccc_across_rows(t,q.sum(2)).mean()))
    save(results,'表276_总分候选与消融配对增益_按人重采样')
    save(output,'表277_双路有向证据总分校准_逐次复核')
    save(full_results,'表278_总分方案等量回配与保留条目方案核查')
    print(pd.DataFrame(results).query('ref=="primary" and band in ["all","10–14"]').iloc[:,[0,2,3,5,6,7,10]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):study();totals()

