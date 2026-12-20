"""Frozen total arm and development controls."""
from distribution26 import heads,fuse
from base26 import *
def policy(f,dist):
    x=dist['trees_conservative'];y=dist['ensemble_conservative']
    later=f.z25;auto=f.auto
    res=dict(previous=f.v24,later=later,tree=x,all_y=y,blended=.5*(x+y),
          auto_y=np.where(auto,y,later),auto_tree=np.where(auto,x,later),auto_mix=np.where(auto,.5*(x+y),later))
    for v in res.values():prove(f.u,v);prove(f.v24,v)
    return res
def on_dev(tag):
    d=data26(tag)
    if tag=='extra':
        from distribution26 import generate
        reg=generate(d)
    else:
        with np.load(T/f'{tag}_dist.npz') as a:reg=dict(a)
    scores=stack_output(d,lambda f:policy(f,{k:x[f.rep,f.row] for k,x in reg.items()}))
    np.savez_compressed(T/f'policy_{tag}.npz',**scores)
    return scorecard(d,scores)
def run():
    q=pd.concat([on_dev(tag) for tag in ['original','interview']])
    save(q,'表490_语义门槛及按访谈方式融合的开发删人筛选')
    print(q.query('mode=="all" and stage=="original"').iloc[:,[2,8,9,10,11,14,15,17,19,20]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
