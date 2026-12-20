"""Assignment tests. Disjoint within-fold pairs, exact observed totals and interview mode.
CMDC additionally requires the same recorded case/control group.
Projection and radius matching use the recipient's own predicted subtotal."""
from crossfit23 import *
from comparisons import exact_pairs,match_projected
def stage_pairs(tag,rep,seq,ids,y,aux,mode,profiles,comparisons,pairs=None):
    out=[]
    t=y.sum(1);yy=y[:,FOCUS]
    if pairs is None:pairs=exact_pairs(t,aux,mode,3.)
    if not len(pairs):return []
    a=pairs[:,0];b=pairs[:,1]
    assert len(np.unique(pairs))==pairs.size
    np.testing.assert_equal(t[a],t[b]);np.testing.assert_equal(mode[a],mode[b])
    assert np.max(abs(aux[a]-aux[b]))<=3.+1.e-8
    for k,ref,channel in comparisons:
        p=profiles[k][pairs];m=profiles[ref][pairs]
        donor=m+(p-m)[:,::-1]
        wrong=fastproj(donor,m.sum(2))
        pres=yy[pairs];left,right,radius=match_projected(m,p,wrong)
        for nm,z,u in [('equal_size',left,right),('as_observed',p,wrong)]:
            delta=((u-pres)**2-(z-pres)**2).mean(1)
            size=np.linalg.norm(z-m,axis=2).mean(1)
            rel=np.linalg.norm(z-u,axis=2).mean(1)
            for j,l in enumerate(pairs):
                out.append(dict(stage=tag,repeat=rep,fold=seq,block=t[l[0]],i=ids[l[0]],j=ids[l[1]],
                      feature=channel,arm=k,base=ref,comparison=nm,avg_mse_gain=delta[j].mean(),
                      gains_i=delta[j,0],gains_f=delta[j,1],gains_c=delta[j,2],
                      radius=size[j],contrast=rel[j]))
    return out
def english_swaps(tag):
    d=dataset(tag);out=[]
    with np.load(C/f'symptoms_{tag}.npz') as f:z=dict(f)
    for q in d.folds:
        mapped={k:v[q.rep,q.row] for k,v in z.items()}
        comparisons=[('blend','template','all'),('blend','half_prior','speech'),('speech','template','single_axis'),
                     ('prior22','template','prior22'),('blend','prior22','replacement')]
        out.extend(stage_pairs(tag,q.rep,q.num,q.te,d.y[q.te],q.s,d.pid[q.te]>=600,mapped,comparisons))
    return out
def cn_swaps(tag,rep,seq,te,ref,mode):
    dt=target_data()
    z,t=one(te,ref,mode,controls=False)
    comparisons=[('axes','neutral','quadratic'),('exact','neutral','all'),('exact','exact_no_voice','speech_conditional'),
       ('exact','exact_no_topic','text_conditional'),('exact','exact_no_attention','attention'),('exact','exact_no_gap','gap')]
    return stage_pairs(tag,rep,seq,te,dt.labels[te],t,dt.group[te],z,comparisons)
def summarize(records):
    df=pd.DataFrame(records)
    rng=np.random.default_rng(230443)
    result=[]
    cols=['stage','feature','arm','base','comparison']
    for keys,rows in df.groupby(cols,sort=False):
        g=rows.avg_mse_gain.to_numpy()
        u,idc=np.unique(rows.block,return_inverse=True)
        sums=np.bincount(idc,weights=g);count=np.bincount(idc)
        sample=rng.integers(len(u),size=(9999,len(u)))
        lo,hi=np.quantile(sums[sample].sum(1)/count[sample].sum(1),[.025,.975])
        active=rows.contrast.to_numpy()>1.e-8
        pairs=np.sort(rows[['i','j']].to_numpy(),1)
        result.append(dict(**dict(zip(cols,keys)),assignments=len(g),unique_people=len(np.unique(pairs)),
               unique_pairs=len(np.unique(pairs,axis=0)),informative=active.sum(),blocks=len(u),avg=g.mean(),lo95=lo,hi95=hi,
               I=rows.gains_i.mean(),F=rows.gains_f.mean(),A=rows.gains_c.mean(),radius=rows.radius.mean(),better=sum(g>1e-9),
               worse=sum(g< -1.e-9),positive_repeats=sum(rows.groupby('repeat').avg_mse_gain.mean()>1.e-9),
               repeats=rows.repeat.nunique()))
    return pd.DataFrame(result)
def main():
    en=[]
    for s in ['original','extra','interview','official']:en.extend(english_swaps(s))
    cn=[]
    for tag in TAGS:
        d=cn_group(tag);cn.extend(cn_swaps(tag,0,0,d.te,d.ref,tag))
    for i,(ref,te) in enumerate(available()[0]):cn.extend(cn_swaps('provided_clean',0,i,te,ref,'T'))
    for index,source,name in [(344,en,'英文固定总分同分等幅个人互换'),(345,cn,'中文校准同分同组等幅个人互换')]:
        result=summarize(source)
        save(result,f'表{index}_'+name)
        print(result.query("comparison=='equal_size' and feature in ['all','speech','speech_conditional','gap']")[['stage','feature','assignments','unique_people','informative','avg','lo95','hi95']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):main()

