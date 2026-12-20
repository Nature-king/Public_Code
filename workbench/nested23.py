"""Re-select both heads within 15 development training folds. No official split.
The upstream base models and feature families remain as chosen in the research history.
"""
from confirm23 import *
from fixed23 import KEY
import focus22_fixed as old
from focus22_features import CACHE
from person20_eval import kernel_inputs,pools
from seven21_model import J
import match23
from scoreaudit23 import CHOICE
def inner_data(d,f):
    for j,(a,h) in enumerate(KFold(5,shuffle=True,random_state=42).split(f.tr)):
        tr,te=f.tr[a],f.tr[h]
        assert not np.intersect1d(tr,f.te).size and not np.intersect1d(te,f.te).size
        with np.load(CACHE/f'deep_{f.num}_{j}.npz') as z:
            np.testing.assert_array_equal(tr,z['learn']);np.testing.assert_array_equal(te,z['val'])
            cv=z['items']
        yield h,NS(tr=tr,te=te,pred=cv.sum(1),cv=cv,u=f.cv[h].sum(1),q=f.cv[h],y=d.y[tr])
def bank(reg,values,where,n):
    for k,x in values.items():
        a=reg.setdefault(k,np.full((n,*x.shape[1:]),np.nan))
        assert np.isnan(a[where]).all()
        a[where]=x
def select_score(d,f,reg):
    unit=NS(n=len(f.tr),Y=f.y,pid=d.pid,idx=f.tr,stage='inner')
    tab=score_report(unit,{k:x[None] for k,x in reg.items()})
    # Inner CV has one run. Require both protocols to improve, like outer screen.
    eligible=tab.query('joint==1 and Auto_joint==1 and Manual_joint==1 and All_drop1_CCC>0 and low_gain>=0 and high_gain>=-1.e-9')
    name=eligible.sort_values('mae_gain',ascending=False).iloc[0].arm if len(eligible) else 'primary'
    return name,len(eligible)
def choose_arm(m,prev,raw,y):
    vals=match23.arms(m,prev,raw)
    ga={k:((m-y)**2-(v-y)**2).mean(0)[:2] for k,v in vals.items()}
    eligible=[k for k,g in ga.items() if g.min()>1.e-10]
    key=max(eligible,key=lambda k:ga[k].mean()) if eligible else 'prior22'
    return key,len(eligible)
def run():
    d=dataset('original');z=views('dev');feat=pool_features('dev');records=[]
    a=old.measurements(d.pid);env=old.database(d.pid)
    x=kernel_inputs('source',d.pid)['weighted'];v=pools('source',d.pid)['confident']
    with np.load(OUT/'nested.npz') as ff:reselect22=ff['nested'][:,:,FOCUS]
    with np.load(C/'support_original.npz') as ff:score=dict(ff)
    with np.load(C/'development_pool.npz') as ff:gap=dict(ff)
    score23=np.full_like(d.total,np.nan);u0=score['primary']
    sym23=np.full_like(d.template,np.nan);joint23=sym23.copy()
    for f in d.folds:
        n=len(f.tr);total_inner={};diff_inner={};prior_inner={}
        for idx,g in inner_data(d,f):
            bank(total_inner,predict(z,g),idx,n)
            bank(diff_inner,match23.train(feat,feat,g.tr,g.te,g.y),idx,n)
            mod=old.PersonalProfile.fit(g.y,g.cv,x[g.tr],v[g.tr])
            base=mod.predict(g.q,x[g.te],v[g.te])
            m=pr(np.broadcast_to(g.y[:,J].mean(0),(len(idx),7)),base.sum(1)-base[:,2])[:,TARGET]
            h=old.readouts(g.y,g.tr,g.te,m,env)
            h.update(old.head(a,g.tr,g.te,m,g.y));h['template']=m
            bank(prior_inner,{k:w for k,w in h.items() if not k.startswith('sham') and k not in ('semantic_foils','direction_spurious')},idx,n)
        assert set(total_inner)==set(score) and set(diff_inner)==set(gap)
        assert all(np.isfinite(p).all() for p in [*total_inner.values(),*diff_inner.values(),*prior_inner.values()])
        y=f.y[:,FOCUS];m=prior_inner['template'];rep=f.rep;row=f.row
        take,ns=select_score(d,f,total_inner)
        score23[rep,row]=score[take][rep,row]
        winners=tuple(min(prior_inner,key=lambda k:np.mean((prior_inner[k][:,j]-y[:,j])**2)) for j in range(3))
        for key,heads,start,out in [('fix22',old.PICK,f.prior,sym23),('all',winners,reselect22[rep,row],joint23)]:
            prev=old.choose(m,prior_inner,heads)
            chosen,npool=choose_arm(m,prev,diff_inner,y)
            if chosen=='prior22':result=start
            else:result=match23.arms(f.m,start,{chosen:gap[chosen][rep,row]})[chosen]
            out[rep,row]=result
            records.append(dict(repeat=rep+1,fold=f.num%5+1,base=key,n_train=n,n_held=len(row),
                 total_arms=len(total_inner)-1,score_eligible=ns,score=take,old_heads='/'.join(heads),
                 pair_arms=len(diff_inner),pair_eligible=npool,pair=chosen))
        if f.num%3==2:print('fit',f.num+1,flush=True)
    with np.load(C/'symptoms_original.npz') as ff:models={k:ff[k] for k in ('template','prior22','blend')}
    items=summary(d,models|dict(nested23=sym23,nested22=reselect22,nested_both=joint23))
    totals=score_report(d,dict(primary=u0,fixed=score[CHOICE],nested23=score23))
    save(records,'表356_开发训练折内重选总分与条目分支的记录')
    save(items,'表357_分支重选后三项个人证据的折外复核')
    save(totals,'表358_分支重选后总分与分组保护的折外复核')
    np.savez_compressed(C/'nested23.npz',score=score23,profile=sym23,both=joint23)
    print(items[['arm','interest','fatigue','attention','IF_gain','gain','both_positive']].round(6).to_string(index=False))
    print(totals[['arm','mae','ccc','mae_gain','ccc_gain','joint','mid_gain']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
