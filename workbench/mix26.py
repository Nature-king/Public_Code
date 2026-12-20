"""Evidence fusion with a soft veto on sleep-only fatigue changes."""
from symptom26 import *
from residual24 import x_axis
from comparisons import match_projected
def updates(f,q):
    a=f.a24;b=f.a25;m=f.m;u=m.sum(1)
    def put(p):return fastproj(p,u)
    h=estimates(q)
    z0=.5*(a['model']+b['model'])
    day=.5*(a['no_sleep']+b['no_sleep'])
    sleep_component=z0-day
    out=dict(r24=a['model'],r25=b['model'],fixed=m,plain=day,mixed=z0)
    # Each veto compares a daytime estimate against the direction of the sleep component.
    # The interest-vs-attention direction is preserved before clipping.
    v=x_axis(sleep_component,'f')
    weak=x_axis(day-m,'f')
    for label,key in [('talk','interaction'),('mean','matched'),('time','course'),('control','sham'),('effort','delivery'),('both','joint')]:
        e=h[key][1,:,1]
        for name,t in [('half',e),('day',e+weak[:,1]),('direct',e+(b['model']-b['no_resid'])[:,1])]:
            w=np.where(t*v[:,1]>0,1.,.25)
            add=put(z0-(1.-w[:,None])*v)
            out[label+'_'+name]=add
            if name=='half':
                out[label+'_reverse']=put(z0-(w[:,None]-.25)*v)
                out[label+'_signal']=move(z0,.25*e)
                out[label+'_signal_gate']=move(add,.25*e)
    out['day_confirm']=put(z0-np.where(weak[:,1:2]*v[:,1:2]>0,0.,.75)*v)
    out['before']=f.last
    return out
def allmatch(d,b):
    rows=[]
    for f in d.folds:
        y=d.y[f.te];mode=f.auto;s=y.sum(1)
        for typ,same in [('total',True),('sleep',y[:,2,None]==y[:,2])]:
            mask=(s[:,None]==s)&(mode[:,None]==mode)&(abs(f.s[:,None]-f.s)<=3)&same
            np.fill_diagonal(mask,False)
            ia,ib=np.where(mask)
            if not len(ia):continue
            m=f.m;v=m[ia];z=y[ia,3]
            for k,p in b.items():
                h=p[f.rep,f.row];donor=fastproj(v+(h-m)[ib],v.sum(1))
                left,right,_=match_projected(v,h[ia],donor)
                err=(right[:,1]-z)**2-(left[:,1]-z)**2
                for name,sel in groups24(d):
                    pick=sel[f.row][ia]
                    if not pick.any():continue
                    ids=ia[pick];weights=1./mask.sum(1)[ids]
                    rows.append(dict(stage=d.stage,mode=name,pair=typ,rep=f.rep,arm=k,sum_effect=err[pick]@weights,people=weights.sum(),partners=len(ids)//2))
    v=pd.DataFrame(rows)
    z=v.groupby(['stage','mode','pair','arm'],as_index=False)[['sum_effect','people','partners']].sum()
    z['F']=z.sum_effect/z.people
    return z
def run():
    a=[];p=[];g=[]
    for tag in ('original','interview'):
        d=data26(tag);h=featurebank(tag)
        reg=stack_output(d,lambda f:updates(f,lookup(f,h)))
        np.savez_compressed(T/f'veto_{tag}.npz',**reg)
        a.append(metrics24(d,reg));g.append(allmatch(d,reg))
        p+=pairs(d,reg,[k for k in reg if k!='fixed'])
    x=pd.concat(a);save(x,'表486_日间活动与睡眠修正方向相符时的保留对照')
    y=pd.concat(g);save(y,'表487_按每个接收者等权的开发全搭档互换')
    v=pd.DataFrame(p).query('comparison=="equal_size"').groupby(['stage','arm']).agg(F=('gains_f','mean'),three=('avg_mse_gain','mean'),pairs=('i','size')).reset_index()
    save(v,'表488_活动与睡眠方向复核的同分非重叠配对')
    w=x.groupby('arm')[['F','F_mae','I','A','three']].min()
    w['full']=v.groupby('arm').F.min()
    w['all_match']=y.query('mode=="all" and pair=="total"').groupby('arm').F.min()
    print(w[(w>0).all(1)].sort_values('F',ascending=False).head(6).round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
