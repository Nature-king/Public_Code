"""Reconstruct the ten-companion prediction from the same fold-level outputs as round 26."""
from robust26 import *
from context27 import X,channel
from freeze26 import verify,PRED,checksum
import json
def companions(a):
    return (a.sum(0,keepdims=True)-a)/(len(a)-1)
def mix(x):return .5*(x+companions(x))
def step26(z):
    p=z['previous'].sum(-1);u=z['primary'].sum(-1);lock=z['combined'].sum(-1);wide=z['r25'].sum(-1)
    sign=np.sign(p.clip(10,14)-p)
    trust=np.clip(.5*sign*(companions(wide-u)+companions(lock-u)),0.,1.)
    step=trust*np.clip(sign*(companions(p)-lock),0.,1.)
    return protected(lock+sign*np.where(step>=.10,step*.5,0.),u,p)
def repeat(z,b):
    t=step26(z);g=mix(z['previous'][:,:,3])
    local=mix(b['model'][:,:,1]-b['no_resid'][:,:,1])
    other=mix(b['sham'][:,:,1]-b['no_resid'][:,:,1])
    def p(v):
        x=z['combined'].copy();x[:,:,3]=(g+v).clip(0.,3.)
        return fixed(x,t)
    return dict(primary=z['primary'],previous=z['previous'],locked=z['combined'],separate=p(local),sham=p(other),
                none=p(0.),opposite=p(-local),combined=p(mix(z['combined'][:,:,3])-g),control_total=fastproj(mix(z['previous']),t))
@lru_cache(None)
def bank():
    allrows=[]
    for j in range(50):
        with np.load(X/f'apply{j}.npz') as h:allrows.append(dict(h))
    return {k:np.stack([x[k] for x in allrows]) for k in allrows[0]}
def layout(k=0):
    # Each held-out participant gets one fold per repeat; no labels, split-balanced and reproducible.
    rng=np.random.default_rng(27001)
    return (np.array([rng.permutation(56)%5 for _ in range(10)])+k)%5+5*np.arange(10)[:,None]
def unpack(bank,ix):
    n=ix.shape[1];a={k:x[ix,np.arange(n)[None,:]] for k,x in bank.items()}
    return {k:v for k,v in a.items() if not k.startswith('ab_')},{k[3:]:v for k,v in a.items() if k.startswith('ab_')}
def write_once(name,pack):
    path=X/name
    if path.exists():
        with np.load(path) as f:
            assert set(f.files)==set(pack)
            for k,v in pack.items():np.testing.assert_allclose(v,f[k],rtol=0,atol=1.e-8,err_msg=k)
    else:np.savez_compressed(path,**pack)
    return checksum(path)
def run():
    verify()
    for tag in ('original','extra'):
        d,b,z=at(tag)
        a=study2(d,z,study(d,z))
        for key,value in repeat(z,b).items():
            np.testing.assert_allclose(value,a[key],rtol=0,atol=1.e-8,err_msg=key)
    comps=[json.loads((X/f'compare{i}.json').read_text('utf8')) for i in range(50)]
    data=[]
    for i,c0 in enumerate(comps):
        with np.load(X/f'base{i}.npz') as q:
            data.append(dict(repeat=i//5+1,fold=i%5+1,n_fit=len(q['tr']),n_check=int(q['n']),test=56,max_first=float(q['errors'].max()),max_all=max(c0.values()),**c0))
    save(data,'表562_五十折重放与既有开发预测的逐层最大差异')
    assert max(v['max_all'] for v in data)<1.e-7
    b=bank();a=[];index=[]
    for k in range(5):
        ix=layout(k);index.append(ix)
        z,ab=unpack(b,ix)
        output=repeat(z,ab)
        for name,v in output.items():
            checkitems(v,v.sum(-1))
            if name!='primary':
                for ref in ('previous','primary'):guard(z[ref].sum(-1),v.sum(-1))
        a.append({k:x.mean(0) for k,x in output.items()})
    np.testing.assert_array_equal(np.sort(np.vstack(index),axis=0),np.broadcast_to(np.arange(50)[:,None],(50,56)))
    arr={k:np.stack([y[k] for y in a]) for k in a[0]}
    code=write_once('replay.npz',arr)
    print('Verified both development banks, 50 folds, all 5 layouts, replay hash',code)
if __name__=='__main__':
    with threadpool_limits(1):run()
