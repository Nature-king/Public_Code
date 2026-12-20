"""Single-source aggregate scorecards, in the user's requested table directory."""
from pathlib import Path
import numpy as np,pandas as pd
from functools import lru_cache
from reproduce22 import W,F,T
C=W/'renew23_local'
@lru_cache(None)
def r(i):
    file,=T.glob(f'表{i}_*.csv')
    return pd.read_csv(file)
def row(i,**kw):
    z=r(i)
    for k,s in kw.items():z=z[z[k]==s]
    assert len(z)==1,(i,kw)
    return z.iloc[0]
def save(rows,tag):
    pd.DataFrame(rows).to_csv(T/(tag+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10f')
def family():
    with np.load(C/'robust_draws.npz') as h, np.load(C/'joint_draws.npz') as j,np.load(C/'hybrid_draws.npz') as b:
        entries={k:h[k] for k in h.files if k!='neutral'}
        entries.update({k:j[k] for k in ['exact_no_voice','exact_no_topic']})
        entries.update({k:b[k] for k in ['half_only','half_three','reverse']})
        data=np.stack([h['neutral']-arr for arr in entries.values()],1)
    rows=[]
    for name,idx in [('MSE_MAE',[0,5]),('all_metrics',list(range(6)))]:
        xs=data[:,:,idx];boot=xs[1:];sd=boot.std(axis=0,ddof=1).clip(1.e-10)
        cut=np.quantile(np.max(abs((boot-boot.mean(axis=0))/sd),axis=(1,2)),.95)
        for j,k in enumerate(entries):
            for a,ix in enumerate(idx):
                metric=['MSE','pair_MSE','interest','fatigue','attention','MAE'][ix]
                val=xs[0,j,a];low,high=np.quantile(boot[:,j,a],[.025,.975])
                rows.append(dict(family=name,n_arms=len(entries),n_metrics=len(idx),arm=k,metric=metric,
                 observed=val,draws=len(boot),low=low,high=high,sim_low=val-cut*sd[j,a],sim_high=val+cut*sd[j,a],critical=cut))
    save(rows,'表382_加入等权与删分支后中文区间的联合敏感性')
def english():
    summary=[];item=[]
    for label,stage in [('官方回顾56人','official'),('开发集3次','original'),('开发集追加10次','extra'),('开发集内自动访谈留出30人','interview')]:
        for name,arm in [('原定稿','primary'),('上轮条目及总分','prior22_joint'),('本轮只升级条目','profile23_only'),('本轮条目及总分','full23')]:
            v=row(348,stage=stage,arm='primary')
            if arm=='prior22_joint':
                prior=row(306,stage=stage,arm='items_and_score')
                tot=row(351 if stage=='official' else 332,stage=stage,arm='prior22')
                m,c,e,mid,im,ia,ic=prior.total_mae,prior.total_ccc,prior.total_rmse,tot.middle,prior.mse8,prior.mae8,prior.ccc8
                np.testing.assert_allclose([m,c,e],[tot.mae,tot.ccc,tot.rmse],atol=1.e-7,rtol=0)
            else:
                a=row(348,stage=stage,arm=arm)
                m,c,e,mid,im,ia,ic=a.total_MAE,a.total_CCC,a.total_RMSE,a.middle_MAE,a.item_MSE,a.item_MAE,a.item_CCC
            summary.append(dict(口径=label,方案=name,人数=v.n,次数=v.repeats,总分MAE=m,总分CCC=c,总分RMSE=e,中间组MAE=mid,
               八项MSE=im,八项MAE=ia,八项平均CCC=ic,较原定稿MAE降低=v.total_MAE-m,较原定稿CCC提高=c-v.total_CCC,
               较原定稿中间组MAE降低=v.middle_MAE-mid,数据来源='表306及表332或351' if arm=='prior22_joint' else '表348'))
        for name,k in [('上轮条目','prior22'),('本轮条目','blend')]:
            a=row(350 if stage=='official' else 324,stage=stage,arm=k)
            item.append(dict(口径=label,方案=name,兴趣MSE降低=a.interest,疲劳MSE降低=a.fatigue,注意力MSE降低=a.attention,
              兴趣疲劳均值降低=a.IF_gain,三项MSE降低=a.gain,三项MAE降低=a.mae_gain,兴趣MAE降低=a.I_mae,疲劳MAE降低=a.F_mae,
              两项同优次数=a.both_positive,切分次数=a.repeats,参照='同总分及三项小计的训练折投影模板'))
    save(summary,'表383_官方56人与开发复核的同版本总分和八项指标')
    save(item,'表384_英文样本的兴趣疲劳和注意力相对模板增益')
def chinese():
    summary=[]
    for i,k,name in [(377,'exact','同分校准'),(377,'complete','仅保留能力文本'),(377,'all_three','同分校准与保留能力组合'),(379,'reselect','训练折八选一'),(379,'equal','固定八分支等权'),(379,'bootstrap','重抽胜率加权'),(379,'bootstrap_weaker','较弱一项优先加权')]:
        m=r(i);reps=m[(m.arm==k)&m.stage.str.startswith('repeat')]
        assert len(reps)==20
        cond=reps[['interest','fatigue','attention']].min(axis=1)>1.e-9
        for key,s in [('provided_clean','按人计权五折76人'),('TAV43','33人校准评估43人'),('T33','43人校准评估33人')]:
            a=row(i,stage=key,arm=k)
            b=row(339,arm='neutral',stratum='all') if key=='provided_clean' else row(337,stage=key,arm='neutral')
            summary.append(dict(口径=s,方案=name,人数=a.n,用中文标签拟合='否' if k=='complete' else '是',三项MSE=b.MSE-a.gain,三项MAE=b.MAE-a.mae_gain,
              三项MSE降低=a.gain,三项MAE降低=a.mae_gain,兴趣MSE降低=a.interest,疲劳MSE降低=a.fatigue,注意力MSE降低=a.attention,兴趣疲劳均值降低=a.pair_gain,
              另20次全体五折三项同时优于模板次数=int(cond.sum()) if key=='provided_clean' else '',
              参照='固定小计并保留注意力的兴趣疲劳均分模板',数据来源='表'+str(i)))
    save(summary,'表385_中文校准的分组互测与重复五折稳定性')
if __name__=='__main__':family();english();chinese()
