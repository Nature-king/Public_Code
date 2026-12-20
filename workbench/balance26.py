"""Tune concordance in the space orthogonal to the fatigue estimate and the total constraint."""
from interact26 import *
from concord25 import assign
from scipy.special import softmax
def calibration(f,h,p,t):
    y=f.y;x=f.cv;u=f.pred
    mu=y.mean(0);ratio=y.std(0)/x.std(0).clip(.15)
    # Match calibration on the original validation scale as a control.
    def protectF(v):
        z=v.copy();z[:,3]=p[:,3]
        q=fixed(z,t)
        np.testing.assert_allclose(q[:,3],p[:,3],atol=1e-8,rtol=0)
        return q
    def correct(p,d):return protectF(p+d)
    # Conditional target vs. predicted spread across items, learned on the inner folds.
    def slope(t,z):
        a=t-t.mean()
        return a@z/(a@a)
    alpha=slope(y.sum(1),y);beta=slope(u,x)
    s=(t-y.sum(1).mean())[:,None]
    c=ccc(y.T,x.T)
    v=p-mu
    mov=s*(alpha-beta)
    # Relative item-specific severity curves. Absolute common movement is projected out.
    def curve(t,a,z):
        w=softmax(-.5*((t[:,None]-a)/3.)**2,axis=1)
        return w@(z-z.mean(0))
    loc=curve(t,y.sum(1),y)-curve(t,u,x)
    w=(ratio-1)*v
    prior=f.q-scorecenters(f.u,mu)
    center=p-scorecenters(t,mu)
    # Rectify the share of the total without scaling every individual deviation equally.
    goal=alpha/np.maximum(c,.25);goal/=goal.sum()
    lower=np.sqrt(y.var(0));lower/=lower.sum()
    raw={'slope':mov,'variance':s*(lower-beta),'gradient':s*(goal-beta),
      'nonlinear':loc,'scale':w,'contrast':(ratio-1)*center,
      'individual':.5*(prior-center),'anchored':np.where((v*mov)>0,mov,0),
      'shared':.5*(loc+mov),'residual':h['rest'],'disagreement':h['contrast'],
      'language':h['full'],'expected':h['error'],'ridge':h['simple']}
    # Estimate conditional residual labels while enforcing that fatigue cannot absorb the remainder.
    raw['movement']=.5*(mov+h['rest'])
    raw['joint']=.5*(w+h['rest'])
    raw['combined']=.5*(loc+h['contrast'])
    result={'raw':p}
    for k,a in raw.items():
        result[k]=correct(p,a)
        result[k+'_half']=correct(p,.5*a)
    return result
def run():
    tables=[]
    for tag in ['original','interview']:
        d=bind(tag);h=hints(tag)
        def one(f):
            h0={k:v[f.rep,f.row] for k,v in h.items()}
            p=align(f,h0)['same_direction']
            return calibration(f,h0,p,f.u26)
        z=stack_output(d,one)
        tables.append(compare26(d,z,z['raw']))
        np.savez_compressed(T/f'cal_{tag}.npz',**z)
    a=pd.concat(tables)
    save(a,'表496_固定疲劳与总分后的其余七项一致性对照')
    print(a.query("mode!='manual'").groupby('arm')[['item_gain','mse_gain','mae_gain']].min().sort_values('item_gain',ascending=False).head(5).round(6).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
