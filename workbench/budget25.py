"""Verify that smoothing does not manufacture coverage with negligible changes."""
from route25 import *
def bounded(u,z,auto,r=1.0,small=.1):
    dx=z-u
    # Decisions among the protocols are based on the known interview mode, not questionnaire fields.
    mag=np.minimum(abs(reflected(u)-u),np.minimum(2.5,np.where(auto,r,1.)*abs(dx)))
    return u+np.sign(dx)*np.where(mag>=small,mag,0.)
def compare():
    d=dev('original')
    with np.load(S/'nested_scores.npz') as z:k=dict(z)
    reg={j:k[j] for j in ['primary','previous','constant_cap']}
    for b in ['spread','spread_protocol','uniform','smooth','free_partial']:
        z=np.where(d.auto,k[b],k['constant_cap'])
        for scale in [1.,1.5,2.]:
            reg[f'{b}_{scale:g}']=bounded(d.total,z,d.auto,scale)
    t=screen(d,reg)
    save(t,'表434_嵌套校准去除微小变动和自动访谈步长复核')
    print(t.query("mode=='auto'").sort_values('loo_ccc',ascending=False).iloc[:6,[2,8,9,10,11,12,14,15,17,18]].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):compare()
