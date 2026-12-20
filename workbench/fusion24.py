"""Small, equal-weight, complementary residual estimates. No Auto flag at inference."""
from residual24 import *
def deltas(f,v,x,t=None,z=None,ref=None,only=False):
    w=basis(f);p=acoustic(f,v,t,ref);s=step(w)
    def get(k,a):
        return x_axis(channel(f,w,x[k],None if z is None else z[k],ref),a)
    # Text direction, within-answer semantic difference, and lower-layer voice.
    txt=get('all_content','f');dirn=get('all_stance','f');snd=get('low','f')
    # Relative anhedonia and concentration correction does not change fatigue before boundary projection.
    align=get('F_earlysign','ia');react=get('all_react','ia')
    return NS(s=s,p=p,txt=txt,dirn=dirn,snd=snd,align=align,react=react)
def profile(f,d,rule,details=False):
    a,b,c,r=rule.split('-')
    shift={'sleep':0.,'text':.5*(d.txt+d.dirn),'mixed':(d.txt+d.dirn+d.snd)/3,
           'acoustic':.5*(d.snd+d.txt),'direction':d.dirn}[a]
    ia={'align':d.align,'react':d.react,'both':.5*(d.align+d.react),'none':0.}[b]
    s={'full':1.,'half':.5}[c]*d.s
    base={'prior':d.p,'half':.5*(d.p+f.m),'isolate':pair(d.p,difference(f.m))}[r]
    def add(h):return fastproj(base+h,f.m.sum(1))
    h=s+shift
    p=add(h+ia)
    if not details:return p
    return dict(model=p,base=base,sleep_only=add(s),no_resid=add(s+ia),no_ia=add(h),no_sleep=add(shift+ia),
          reverse=add(s-shift+ia),flip_sleep=add(shift-s+ia),no_acoustics=fastproj(f.m+s+shift+ia,f.m.sum(1)),
          sleep_template=fastproj(f.m+s,f.m.sum(1)),linear=effects(f)['simple'],sleep_full=effects(f)['sleep'],prior=f.last,template=f.m)
def selection():
    tables=[]
    for tag in ['original','interview']:
        v=pool_features('dev');x=blocks24(v);d=data(tag)
        def one(f):
            a=deltas(f,v,x)
            return {k:profile(f,a,k) for k in (f'{g}-{i}-{j}-{r}' for g in ['mixed','acoustic','direction','text','sleep']
                      for i in ['both','none'] for j in ['half','full'] for r in ['prior','half','isolate'])}
        b=stack_output(d,one)
        np.savez_compressed(R/f'fusion_{tag}.npz',**b)
        tables.append(metrics24(d,b))
    tab=pd.concat(tables)
    save(tab,'表390_睡眠与日间表现的等权组合开发筛选')
    z=tab.groupby('arm')[['F','F_mae','I','A','three']].min()
    print(z[z.min(1)>0].round(5).to_string())
    print(z.assign(worst=z.min(1)).sort_values('worst',ascending=False).iloc[:5].round(5))
if __name__=='__main__':
    with threadpool_limits(1):selection()
