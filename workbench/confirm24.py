"""Check fixed total against prior, pure distribution and fixed cutoff. Score out of fold."""
from score24 import *
KEY='item_single_adaptive'
def verify_key():
    a=pd.read_csv(next(O.glob('表398_*')))
    assert merit(a).index[0]==KEY
    assert a.arm.nunique()==40
def evaluate(v,f):
    z,other,last=evidence(v,f,'item');p=z['item'];y=f.y.sum(1);u=f.u
    mu=y.mean();sig=np.sign(np.clip(u,10.,14.)-u)
    c=float(ccc(y,f.pred));sd=y.std()
    rad=np.minimum(abs(reflected(u)-u),sd/2)
    approved=np.minimum(rad,np.maximum(0.,sig*(other-u)-2.))
    score=risk_gain(p,u,mu,sd,c,approved)
    oldp=risk_gain(z['previous'],u,mu,sd,c,approved)
    mae=u+sig*np.clip(sig*((p>.5).sum(1)-u),0.,approved)
    con=u+sig*np.clip(sig*(mu+(p.sum(1)-mu)/c-u),0.,approved)
    return dict(primary=u,last=last,model=score,without_items=oldp,
        without_gate=risk_gain(p,u,mu,sd,c,rad),gate_mean_only=risk_gain(p,u,mu,sd,c,np.minimum(rad,np.maximum(0.,sig*(mu-u)-2.))),
        mae_only=mae,ccc_only=con,one_point=risk_gain(p,u,mu,sd,c,np.minimum(1.,approved)))
def run():
    verify_key();v=views('dev');alltabs=[]
    for stage in DEV:
        d=data(stage)
        z=stack_output(d,lambda f:evaluate(v,f))
        if stage!='extra':
            with np.load(R/f'risk_{stage}.npz') as h:
                np.testing.assert_allclose(h[KEY],z['model'],atol=1.e-8)
        np.testing.assert_allclose(d.v23,z['last'],atol=1e-8)
        np.savez_compressed(R/f'total_{stage}.npz',**z)
        alltabs.append(audit_score(d,z))
    m=pd.concat(alltabs)
    save(m,'表400_总分规则锁定后的开发复查与模块移除')
    print(m.query("stage=='extra' and arm in ['last','model']").iloc[:,[1,4,5,6,7,9,11,15,18]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
