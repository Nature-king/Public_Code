"""Additional diagnostics on locked arms. Do not modify or replace official predictions."""
from evaluate27 import *
def detail27(stage,y,vals,main,ref):
    a,b=vals[main],vals[ref]
    t=y.sum(1);h=a.sum(1)-b.sum(1);u=abs(b.sum(1)-t)-abs(a.sum(1)-t)
    v=abs(b[:,3]-y[:,3])-abs(a[:,3]-y[:,3])
    ans=[]
    for group,lim in [('all',None),('low',(0,4)),('moderate',(5,9)),('middle',(10,14)),('high',(15,24))]:
        m=np.ones(len(y),bool) if lim is None else (t>=lim[0])&(t<=lim[1])
        def stats(g):
            return dict(change=g.sum(),gain=g.mean(),better=sum(g>EPS),worse=sum(g< -EPS),large_help=sum(g>=.10),large_harm=sum(g<=-.10),
             one=sum(g>=1),max_gain=g.max(),max_loss=min(0.,g.min()),concentration=max(g.max(),0.)/max(g.clip(0).sum(),EPS),
             sum_remaining=g.sum()-g.max())
        for target,a0 in [('total',u),('fatigue',v)]:
            ans.append(dict(stage=stage,arm=main,ref=ref,group=group,target=target,n=m.sum(),**stats(a0[m])))
    return ans
def check_factor(y,data,stage):
    layouts=range(5) if stage=='official' else [0]
    rows=[]
    for layout in layouts:
        arms={k:(x[layout] if stage=='official' else x.mean(0)) for k,x in data.items()}
        for k,r in [('model','background'),('model','none'),('localonly','none'),('model','localonly'),('model','flip'),('model','placebo'),('model','paired_control')]:
            p,b=arms[k],arms[r]
            gain=gains(y,p,b);g=abs(y[:,3]-b[:,3])-abs(y[:,3]-p[:,3])
            win=int((g>EPS).sum());loss=int((g< -EPS).sum())
            ma,c=deleted(y[:,3],p[None,:,3],b[None,:,3],np.arange(len(y))[:,None])
            rows.append(dict(stage=stage,layout=layout,arm=k,ref=r,n=len(y),**gain,F_loo_MAE=ma.min(),F_loo_CCC=c.min(),F_joint=((ma>EPS)&(c>EPS)).sum(),
                F_sign_p=binomtest(win,win+loss).pvalue if win+loss else 1.))
    return rows
def run():
    y,s,raw0=read();reg={k:x[0] for k,x in raw0.items()};records=[];delrows=[];ci=[];extra=[]
    for main,ref in [('previous','primary'),('model','primary'),('model','previous'),('model','background'),('localonly','none'),
         ('replay_separate','replay_previous'),('replay_separate','previous'),('protected_separate','previous')]:
        records.extend(detail27('official',y,reg,main,ref))
    extra.extend(check_factor(y,raw0,'official'))
    for u in paired(y,reg,[('localonly','none'),('background','none'),('model','background'),('model','localonly'),('model','paired_control'),
                          ('replay_separate','replay_none'),('model','no_split'),('replay_none','replay_previous')]):ci.append(dict(stage='official',**u))
    for tag in ['original','extra']:
        d,_,z=at(tag)
        with np.load(X/f'items_{tag}.npz') as a,np.load(X/f'fat_{tag}.npz') as b:
            vals={k:a[k] for k in ['previous','primary','separate']}
            p=a[ITEM];t=p.sum(-1)
            for k,x in b.items():
                r0=p.copy();r0[:,:,3]=x;vals[k]=fixed(r0,t)
                np.testing.assert_allclose(vals[k][:,:,3],x,atol=1e-7)
            np.testing.assert_allclose(p,vals['model'],atol=1e-7)
        for mode,g in groups24(d):
            label=tag+'_'+mode
            y=d.Y[g];v={k:x[:,g] for k,x in vals.items()};p={k:x.mean(0) for k,x in v.items()}
            extra.extend(check_factor(y,v,label))
            for k,b in [('model','previous'),('model','primary'),('model','separate')]:
                records.extend(detail27(label,y,p,k,b))
                delrows.extend([dict(stage=label,arm=k,ref=b,**r) for r in delete(y,p[k],p[b])])
            for u in paired(y,p,[('model',k) for k in ['previous','separate','background','none','flip','placebo']]+[('localonly','none')]):
                ci.append(dict(stage=label,**u))
    for i,(lst,title) in enumerate(zip([records,delrows,extra,ci],['各组总分和疲劳的净贡献','开发融合删一人两人及整组','声音基准与局部修正的交叉对照','总分与疲劳交叉对照区间']),586):save(lst,'表'+str(i)+'_分开融合'+title)
    print(pd.DataFrame(extra).query('stage=="official" and layout==0')[['arm','ref','F_ccc','F_mae','F_mse','F_joint']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
