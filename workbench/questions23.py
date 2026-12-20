"""Question-topic mechanism check. Prompt positions are inferred, never outcome labels.
Compare the aligned answers with other questions and unrestricted selection.
"""
from orient23 import *
from scipy.special import softmax
def raw(side):
    with np.load(C/f'{side}_topics.npz') as z:
        ids,off,q,sal,qual,prob=[z[k] for k in ['ids','off','q','sal','qual','prob']]
    if side=='source':
        lut={str(k):i for i,k in enumerate(ids)}
        take=np.array([lut[str(k)] for k in dataset('original').pid])
    else:
        np.testing.assert_array_equal(ids,groups(side));take=np.arange(len(ids))
    # Same statement pairs are applied to each response in the set.
    full=prob[...,1]-prob[...,0];ent=prob[...,1]
    cue=.5*(full[:,:,[0,2]]-full[:,:,[1,3]])
    supported=np.maximum(ent[:,:,[0,2]],ent[:,:,[1,3]])
    avg=cue.mean(-1)
    z=cue*(1-.75*ent[:,:,4:5])
    values=dict(direction=z.mean(-1),signed=avg,confident=(z*supported).mean(-1),
         anticipation=z[:,:,0],experience=z[:,:,1],presence=ent[:,:,[0,2]].mean(2),
         denial=-ent[:,:,[1,3]].mean(2))
    out={};counts=[]
    def push(k,v):out.setdefault(k,[]).append(v)
    for i in take:
        s=slice(off[i],off[i+1]);n=off[i+1]-off[i]
        w=softmax(1.5*sal[s],axis=0)
        p=qual[s];p=p/p.sum()
        win=q[s,None]==np.array([[6,7,6]])
        keep=win.sum(0)>0
        counts.append(keep)
        for k,v in values.items():
            x=v[s].astype(float)
            centered=x-p@x
            weighted=(w*centered).sum(0)
            push(k+'_retrieval',weighted)
            if side=='source':push(k,weighted);continue
            push(k,(centered*win).sum(0))
            if k!='direction':continue
            push('all_mean',p@x)
            push('uncentered',(win*x).sum(0))
            push('pooled',.5*weighted+.5*(centered*win).sum(0))
            for delta in [1,2,3,4,5,6,7,8,9,10,11]:
                r=q[s,None]==(np.array([[5,6,5]])+delta)%12+1
                push('shift'+str(delta),(r*centered).sum(0))
    return {k:np.stack(v) for k,v in out.items()},np.stack(counts)
def slope(x,y):
    # Common slope in standardized coordinates, estimated on the source.
    a=(x-x.mean(0))/x.std(0).clip(.02)
    v=dcenter(a);u=dcenter(y[:,FOCUS])
    Q=contrast_matrix(y,'matched')
    f=Q@v;t=Q@u
    return np.maximum(0.,np.sum(f*t)/(np.sum(f*f)+len(a)))
def residual_score(x,keep,ref,te):
    n=keep[ref].sum(0)
    p=(x[ref]*keep[ref]).sum(0)/n
    sd=np.sqrt((((x[ref]-p)*keep[ref])**2).sum(0)/n).clip(.02)
    return np.clip((x[te]-p)/sd,-2.5,2.5)*keep[te]
def ready():
    src,_=raw('source');tgt,valid=raw('target')
    return NS(src=src,tgt=tgt,valid=valid,slope=slope(src['direction'],dataset('original').Y))
def study():
    h=ready();print('English common slope',h.slope,'valid',h.valid.sum(0))
    records=[]
    for tag in ['TAV43','T43','T33']:
        d=cn_group(tag);te,ref=d.te,d.ref
        u=d.m.sum(1)
        equal=pair(d.m,np.zeros(len(te)));all_equal=np.tile(u[:,None]/3.,(1,3))
        bank=dict(english=d.m,neutral=equal,uniform=all_equal)
        for k,x in h.tgt.items():
            valid=h.valid if k in ['direction','confident','signed','anticipation','experience','denial','presence','uncentered'] else np.ones_like(h.valid,dtype=bool)
            v=residual_score(x,valid,ref,te)
            step=dcenter(v)
            bank[k]=project(.05*step,equal)
            if k=='direction':
                bank['source']=project(h.slope*step,equal)
                bank['reverse']=project(-.05*step,equal)
                bank['pair']=pair(equal,.05*difference(v))
                bank['attention']=project(.05*step@U[:,1:]@U[:,1:].T,equal)
                bank['from_english']=project(.05*step,d.m)
        q=summary(NS(stage=tag,n=len(te),reps=1,Y=d.y,template=equal[None]),{k:v[None] for k,v in bank.items()})
        save_to={k:v for k,v in bank.items()}
        np.savez_compressed(C/f'topic_preds_{tag}.npz',**save_to)
        q['slope']=h.slope;q['valid_I']=h.valid[te,0].sum();q['valid_F']=h.valid[te,1].sum()
        records.append(q)
        if tag!='T43':
            print(tag,q.query("arm in ['direction','source','direction_retrieval','signed','anticipation','experience','pooled','all_mean','reverse','uniform','pair','attention','confident']")[['arm','gain','interest','fatigue','attention','gap','mae_gain']].round(5).to_string(index=False))
    save(pd.concat(records,ignore_index=True),'表336_CMDC按访谈主题的支持与否认配对_零标签')
    return records
if __name__=='__main__':
    with threadpool_limits(1):study()

