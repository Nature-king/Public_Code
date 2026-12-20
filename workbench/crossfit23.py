"""Clean the locally supplied CMDC splits without altering their test lists.
Block test members from every fit and reference. Count repeated test subjects once.
Only frozen base text totals are available for everyone.
"""
import re
from axes23 import *
from sklearn.model_selection import StratifiedKFold
TAGS=['TAV43','T43','T33']
def available():
    ids=groups('target')
    d=pd.read_excel(D/'CMDC/part8/5FoldSplitInfo.xlsx',header=None)
    assert 'all subjects' in d.iloc[0,0]
    assert list(d.iloc[2,1:])==['MDD','HC','MDD','HC']
    def grab(row,i):
        members=[]
        for j,k in enumerate(('MDD','HC')):
            for lo,hi in re.findall(r'(\d+)\s*-\s*(\d+)',str(row.iloc[j+i])):
                members.extend(u for u,x in enumerate(ids) if x.startswith(k) and int(re.search(r'\d+',x)[0]) in range(int(lo),int(hi)+1))
        assert len(set(members))==len(members)
        return np.sort(members)
    clean=[];check=[]
    for k in range(5):
        x=d.iloc[3+k];tr0=grab(x,1);te=grab(x,3)
        tr=np.setdiff1d(tr0,te)
        assert not np.intersect1d(tr,te).size
        np.testing.assert_array_equal(np.r_[tr,te][np.argsort(np.r_[tr,te])],np.arange(76))
        clean.append((tr,te))
        check.append(dict(fold=k+1,available_train=len(tr0),available_test=len(te),overlap_removed=len(tr0)-len(tr),train=len(tr),final_overlap=0))
    times=np.bincount(np.concatenate([te for _,te in clean]),minlength=76)
    assert times.min()==1 and times.max()==2 and sum(times>1)==11 and sum(z['overlap_removed'] for z in check)==3
    return clean,pd.DataFrame(check).assign(unique_people=sum(times>0),repeated_people=sum(times>1),assignments=times.sum())
def cross_bank(te,ref,w,yr,m,speech,controls=True):
    x=make_views(ref,w,speech)
    z=latent(m,x,te,ref,yr,w,True)
    b=z['neutral']
    def exact(dx,design,anchor=b):
        return project(fitted(dx,te,ref,yr,w,design,'exact'),anchor)
    d=exact(x,[(0,1),(2,)])
    np.testing.assert_allclose(d,z['exact'],rtol=0,atol=1e-9)
    z['exact_no_voice']=exact(x,[(1,),(2,)])
    z['exact_no_topic']=exact(x,[(0,),()])
    z['exact_no_gap']=exact(x,[(),(2,)])
    z['exact_no_attention']=exact(x,[(0,1),()])
    z['exact_reverse']=project(-fitted(x,te,ref,yr,w,[(0,1),(2,)],'exact'),b)
    if controls:
        z['local_mean']=pair(m,(w@difference(yr[:,FOCUS]))[:,None])
        old=z['exact'];z['no_condition_contrast']=z['no_condition']
        # Reference-only baselines for general scores and local priors.
        ss=target_data().d['frozen_T_s']
        st=zscore(np.broadcast_to(ss[None,:,None],(len(w),len(ss),1)),ref,w)
        z['score_trend']=project(fitted(st,te,ref,yr,w,[(0,),(0,)],'unconditional'),b)
        full=np.c_[target_data().x['selftext'],target_data().x['low']]
        if len(w)==1:
            a,h=blocks(full[ref],full[te],None,False)
            head=fit_eye(a,h,yr,contrast_matrix(yr,'matched'),False,16.)
            z['local_refit']=project(head,b)
            mu=yr[:,FOCUS].mean(0)
            z['local_template']=fastproj(np.broadcast_to(mu,m.shape),m.sum(-1))
        for k in ['direction_retrieval',*[f'shift{j}' for j in range(1,12)]]:
            dx=make_views(ref,w,speech,k)
            z['exact_'+k]=exact(dx,[(0,1),(2,)])
    return z
def one(te,ref,tag='T',controls=True):
    rt=target_data();w=np.ones((1,len(ref)))/len(ref)
    assert not np.intersect1d(te,ref).size
    ys=rt.labels[ref]
    s=transfer_score(rt.x['low'],ref,w,english_axis())
    m,t=template_cn(tag,te,ref,w)
    z=cross_bank(te,ref,w,ys,m,s,controls=controls)
    for k,x in z.items():
        assert np.isfinite(x).all() and x.min()>-1e-8 and x.max()<3+1e-8
        np.testing.assert_allclose(x.sum(-1),m.sum(-1),atol=1e-8,rtol=0)
    return {k:x[0] for k,x in z.items()},t[0]
def test_fit(splits,tag,detail=True):
    d=target_data();y=d.labels[:,FOCUS];seen=np.zeros(76,int)
    track={};folds=[];subsets=[];totals=np.zeros(76)
    for i,(tr,te) in enumerate(splits):
        z,t=one(te,tr,controls=detail)
        seen[te]+=1;totals[te]+=t
        for k,x in z.items():
            prev=track.setdefault(k,[np.zeros_like(y),np.zeros_like(y),np.zeros_like(y)])
            err=x-y[te]
            prev[0][te]+=err**2;prev[1][te]+=abs(err);prev[2][te]+=x
            base=z['neutral']-y[te]
            gain=(base**2-err**2).mean(0)
            folds.append(dict(split=tag,fold=i+1,arm=k,n=len(te),reference=len(tr),gain=gain.mean(),mae_gain=(abs(base)-abs(err)).mean(),interest=gain[0],fatigue=gain[1],attention=gain[2]))
    assert seen.min()>=1
    weights=seen[:,None]
    pools={k:np.stack(v)/weights for k,v in track.items()}
    base=pools['neutral']
    if detail:
        np.savez_compressed(C/f'cross_{tag}.npz',counts=seen,total=totals/seen,**pools)
    rows=[]
    for k,(sq,ab,p) in pools.items():
        for stratum,mask in [('all',seen>=1),('group43',np.arange(76)<43),('group33',np.arange(76)>=43),('MDD',d.group==1),('HC',d.group==0)]:
            if not detail and stratum!='all':continue
            q=sq[mask];h=ab[mask];g=(base[0][mask]-q).mean(0)
            rows.append(dict(split=tag,stratum=stratum,arm=k,n=sum(mask),assignments=seen[mask].sum(),MSE=q.mean(),MAE=h.mean(),
                    gain=g.mean(),mae_gain=(base[1][mask]-h).mean(),interest=g[0],fatigue=g[1],attention=g[2],
                    CCC_averaged_prediction=macro_ccc(y[mask],p[None,mask]),gain_vs_english=(pools['english'][0][mask]-q).mean()))
    return pd.DataFrame(rows),pd.DataFrame(folds)
def main():
    splits,checks=available();save(checks,'表338_CMDC随库五折编号重叠与清理核查')
    rows,folds=test_fit(splits,'provided_clean')
    save(rows,'表339_CMDC清理版随库五折按人计权的迁移复核')
    save(folds,'表340_CMDC清理版随库五折逐折结果')
    print(rows.query("stratum=='all' and arm in ['axes','exact','neutral','uniform','english','local_mean','exact_no_voice','exact_no_topic','score_trend','local_template','local_refit','exact_reverse','exact_direction_retrieval']")[['arm','MSE','gain','mae_gain','interest','fatigue','attention']].round(5).to_string(index=False),flush=True)
    print(folds.query('arm=="exact"').iloc[:,[1,3,5,6,7,8,9]].round(5).to_string(index=False),flush=True)
    d=target_data();mask=d.group.astype(int)+2*(np.arange(76)>=43)
    repeated=[]
    for seed in range(23,43):
        folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(np.arange(76),mask))
        q,_=test_fit(folds,'repeat_'+str(seed),detail=False);repeated.append(q)
    ans=pd.concat(repeated,ignore_index=True)
    save(ans,'表341_CMDC固定双分差法重复20次不重叠五折')
    print(ans.query("arm=='exact'").iloc[:,[7,8,9,10,11]].agg(['mean','min','max']).round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):main()

