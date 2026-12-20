"""Paired uncertainty and reference perturbation. Refit local slopes after resampling.
The English fit and historical choices remain fixed."""
from crossfit23 import *
def diff_table(name,k,b,n,nr,g,note):
    rows=[]
    for i,metric in enumerate(['MSE','pair_MSE','interest','fatigue','attention','MAE']):
        val=g[1:,i]
        lo,hi=np.quantile(val,[.025,.975])
        rows.append(dict(group=name,arm=k,ref=b,n=n,reference_n=nr,metric=metric,gain=g[0,i],low95=lo,high95=hi,
           positive_draw_fraction=np.mean(val>1.e-10),draws=len(val),conditioning=note))
    return rows
def stats(sq,ab):
    return np.concatenate([sq.mean(-1,keepdims=True),sq[...,:2].mean(-1,keepdims=True),sq,ab.mean(-1,keepdims=True)],axis=-1)
def estimates(tag,nboot=4999):
    d=cn_group(tag);dt=target_data();te=d.te;ref=d.ref
    yr=dt.labels[ref];n=len(te);nr=len(ref)
    r=np.random.default_rng(23095+len(te));y=d.y[:,FOCUS]
    w=np.vstack([np.full(nr,1./nr),r.multinomial(nr,np.ones(nr)/nr,size=nboot)/nr])
    weight=np.vstack([np.full(n,1./n),r.multinomial(n,np.ones(n)/n,size=nboot)/n])
    values={}
    for start in range(0,len(w),64):
        wr=w[start:start+64];wt=weight[start:start+64]
        m,t=template_cn(tag,te,ref,wr)
        speech=transfer_score(dt.x['low'],ref,wr,english_axis())
        z=cross_bank(te,ref,wr,yr,m,speech,controls=False)
        if start==0:
            with np.load(C/f'axes_{tag}.npz') as f:
                for k in f.files:
                    if k in z:np.testing.assert_allclose(f[k],z[k][0],rtol=0,atol=1.e-8)
        for name,x in z.items():
            e=x-y;g=stats(e*e,abs(e))
            values.setdefault(name,[]).append((wt[:,:,None]*g).sum(1))
    store={k:np.vstack(x) for k,x in values.items()}
    np.savez_compressed(C/f'cnboot_{tag}.npz',**store)
    rows=[]
    for k in ('axes','exact'):
        for b in ('neutral','english','uniform','axes','exact_no_voice','exact_no_topic','exact_no_attention','exact_no_gap','exact_reverse','no_condition'):
            if k==b or k=='axes' and b.startswith('exact'):continue
            rows.extend(diff_table(tag,k,b,n,nr,store[b]-store[k],'both_groups'))
    return rows
def five(n=76,draws=19999):
    rng=np.random.default_rng(23097)
    w=np.vstack([np.ones(n)/n,rng.multinomial(n,np.ones(n)/n,size=draws)/n])
    with np.load(C/'cross_provided_clean.npz') as f:
        targets={k:w@stats(f[k][0],f[k][1]) for k in f.files if k not in ['counts','total']}
    rows=[]
    for k in ['axes','exact']:
        for ref in ['neutral','english','uniform','axes','local_template','local_refit','score_trend','exact_no_voice','exact_no_topic','exact_reverse','exact_no_gap','exact_no_attention','exact_direction_retrieval']:
            if k==ref:continue
            rows.extend(diff_table('provided_clean',k,ref,n,'varies',targets[ref]-targets[k],'participant_given_predictions'))
    return rows
def main():
    records=[]
    for tag in TAGS:
        rows=estimates(tag);records.extend(rows)
        print(tag,pd.DataFrame(rows).query("arm=='exact' and ref=='neutral'")[['metric','gain','low95','high95','positive_draw_fraction']].round(6).to_string(index=False),flush=True)
    save(records,'表342_中文双分差模型的双向校准与评估重采样')
    rows=five();save(rows,'表343_清理五折同人合并后固定预测区间')
    print(pd.DataFrame(rows).query("arm=='exact' and ref=='neutral'")[['metric','gain','low95','high95','positive_draw_fraction']].round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):main()

