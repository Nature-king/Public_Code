"""Daytime-only update with separate estimates of common and interview-specific effects."""
from fatigue25 import *
def combine(f,b,h,auto):
    m=f.m;t=m.sum(1)
    day=b['no_sleep']
    def proj(p):return fastproj(p,t)
    v=np.array([-.5,1.,-.5])
    def signal(name,col='average'):
        s=h[name]
        u=s.mean(0) if col=='average' else s[0]
        return np.outer(u,v)
    voice=signal('aud')
    txt=signal('impact')
    activity=signal('impact','same')
    # Weighting by known interview mode. Never infer any symptom from mode alone.
    fit=np.where(auto[:,None],voice,txt)
    alt=np.where(auto[:,None],.5*(voice+activity),.5*(txt+signal('answer','same')))
    u=f.p24
    bal=proj(m+x_axis(day-m,'ia'))
    # Reduce the share of sleep if repeated direct activity evidence supports a different direction.
    simple=.5*(u+day)
    candidates={'old':u,'day':day,'template':m,'neutral':bal,'mix':simple}
    for name,p in [('attenuate',simple),('separate',.5*(bal+day)),('one_third',(bal+day+u)/3.),('balance',.5*(bal+u))]:
        for k,d in [('mode',fit),('joint',alt),('universal',.5*(voice+txt)),('voice',voice),('text',txt)]:
            candidates[name+'_'+k]=proj(p+.5*d)
        candidates[name+'_zero']=p
    return candidates
def study():
    records=[];sw=[]
    for tag in ('original','interview'):
        d=dev(tag);e=episodes('dev')
        with np.load(R/f'profile_{tag}.npz') as z:a=dict(z)
        def one(f):
            h=fit_response(f,e,which=['aud','impact','answer'])
            return combine(f,{k:t[f.rep,f.row] for k,t in a.items()},h,d.pid[f.te]>=600)
        out=stack_output(d,one)
        np.savez_compressed(S/f'separate_{tag}.npz',**out)
        records.append(metrics24(d,out))
        cases=[(k,'template','all') for k in out if k!='template']
        for f in d.folds:
            z={k:x[f.rep,f.row] for k,x in out.items()}
            sw.extend(stage_pairs(tag,f.rep,f.num,f.te,d.y[f.te],f.s,d.pid[f.te]>=600,z,cases))
    q=pd.concat(records);save(q,'表437_活动相关语音和文本增量与睡眠权重开发比较')
    s=sum_swaps(sw);save(s,'表438_不同睡眠依赖下的疲劳证据归属')
    r=q.groupby('arm')[['F','F_mae','I','A','three']].min()
    r['swap']=s.query('comparison=="equal_size"').groupby('arm').F.min()
    print(r.sort_values('F',ascending=False).head(7).round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(1):study()
