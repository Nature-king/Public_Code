"""Fixed speech contrast and cross-corpus controls. See items23_choice.md."""
from match23 import *
import sys
KEY='low-basic-phq'
ITEMS=('interest','fatigue','attention')
def bank(m,p,base):
    diff=difference
    v=base['basic']
    s=p.copy();s[...,0:2]=s[...,0:2].mean(-1,keepdims=True)
    tab={'template':m,'prior22':p,
       'blend':pair(p,.5*(diff(p)+diff(m)+v)),'reverse':pair(p,.5*(diff(p)+diff(m)-v)),
       'half_prior':pair(p,.5*(diff(p)+diff(m))),'speech':pair(m,diff(m)+v),
       'no_gap':pair(p,diff(m)),'speech_old_att':pair(p,diff(m)+v),
       'shrink_speech':pair(m,diff(m)+.5*v)}
    for k,x in base.items():
        if k=='basic':continue
        tab[k]=pair(m,diff(m)+x)
        tab[k+'_blend']=pair(p,.5*(diff(p)+diff(m)+x))
    for k,q in tab.items():
        np.testing.assert_allclose(q.sum(-1),m.sum(-1),atol=1e-8,rtol=0)
        if k not in ['prior22','template']:np.testing.assert_allclose(q[...,:2].sum(-1),p[...,:2].sum(-1) if k.endswith('_blend') or k in ['blend','reverse','half_prior','no_gap','speech_old_att'] else m[...,:2].sum(-1),atol=1e-8,rtol=0)
    return tab
def predict(v,t,tr,te,y,ref=None,main_only=False):
    x=v['low'][tr];xt=t['low'][te]
    a,b=blocks(x,xt,t['low'][ref] if ref is not None else None,False)
    pred={'basic':delta(a,b,tr,y,'basic','matched')[:,0]}
    if main_only:return pred
    pred.update(raw=delta(a,b,tr,y,'plain','matched')[:,0],ordinary=delta(a,b,tr,y,'basic','ordinary')[:,0],
                 rich=delta(a,b,tr,y,'rich','matched')[:,0])
    var=train(v,t,tr,te,y,ref,keys=['L4long-basic-phq','L4center-rich-phq'])
    return dict(**pred,duration=var['L4long-basic-phq'],contrast=var['L4center-rich-phq'])
def english(name):
    d=dataset(name)
    v=pool_features('full' if name=='official' else 'dev')
    raw=stack_output(d,lambda f:predict(v,v,f.tr,f.te,f.y,main_only=name=='official'))
    if name=='original':
        with np.load(C/'development_pool.npz') as z:
            np.testing.assert_allclose(z[KEY],raw['basic'],rtol=0,atol=1.e-8)
    z=bank(d.template,d.old[:,:,FOCUS],raw)
    z.update({'prior21':d.p21[:,:,FOCUS],'score_template':baselines(d)['score_template']})
    np.savez_compressed(C/('symptoms_'+name+'.npz'),**z)
    tab=summary(d,z)
    return tab
@lru_cache(None)
def chinese22():
    from cn22_transfer import measurements,cn_audio,transfer
    tr=dataset('original')
    pid=groups('target')
    v=measurements(tr.pid);t=cn_audio(pid)
    a=pool_features('dev')['single'];b=pool_features('cn')['single']
    pred={}
    prev=pd.read_csv(next(O.glob('表308_*')))
    for tag in ['TAV43','T43','T33']:
        d=cn_group(tag)
        z=transfer(v,t,tr.y,d.te,d.ref,d.m,a,b)['assigned']
        old=prev.query('group==@tag and arm=="assigned"').iloc[0]
        np.testing.assert_allclose(np.mean((z-d.y[:,FOCUS])**2),old.mse,atol=1.e-8,rtol=0)
        pred[tag]=z
    return pred
def cn(tag):
    d=cn_group(tag);tr=dataset('original')
    v=pool_features('dev');t=pool_features('cn')
    raw=predict(v,t,np.arange(218),d.te,tr.y,d.ref)
    z=bank(d.m,chinese22()[tag],raw)
    np.savez_compressed(C/('symptoms_'+tag+'.npz'),**z)
    return summary(NS(Y=d.y,stage=tag,n=len(d.te),reps=1,template=d.m[None]),{k:v[None] for k,v in z.items()})
def run(names):
    tbl=[]
    for s in names:
        tab=english(s) if not s.startswith('T') else cn(s)
        tbl.append(tab)
        print(s,tab[tab.arm.isin(['template','prior22','blend','speech','ordinary','raw','duration','half_prior'])].iloc[:,[1,4,6,7,8,9,10,12]].round(5).to_string(index=False),flush=True)
    return pd.concat(tbl,ignore_index=True)
if __name__=='__main__':
    with threadpool_limits(1):
        target=sys.argv[1:] or ['original','extra','interview','TAV43','T43','T33']
        frame=run(target)
        if len(target)==6:save(frame,'表324_固定语音分差在开发及中文两组的迁移复核')
        elif target==['official']:save(frame,'表350_官方三项分差回顾与固定对照')

