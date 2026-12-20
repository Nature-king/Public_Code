"""Locked follow-up to score21_margin in previously inspected cohorts. The
1.645 buffer is a fixed training multiplier, NOT a confidence interval.
If ineligible do not run the retrospective candidate."""
from score21_margin import *
from seven21_study import O
from total21_guard import check

MAIN='paired_1.645'
ARMS=[(v,1.645) for v in METHODS]
def main():
    orig=pd.read_csv(next(O.glob('表272_*')))
    assert check(orig).iloc[0].arm==MAIN
    results=[]
    for stage in ['original','extra','interview']:
        a=run(stage,ARMS,MAIN)
        if stage=='original':np.testing.assert_allclose(orig[orig.arm==MAIN]['MAE'],a[a.arm==MAIN]['MAE'],atol=1e-8)
        results.append(a)
    held=results[2].query('arm==@MAIN').iloc[0]
    ok=MAIN in set(check(results[1]).arm) and held.mae_gain>=0 and held.ccc_gain>=0
    (NEW/'confirm.json').write_text(json.dumps(dict(method=MAIN,eligible=bool(ok))),encoding='utf-8')
    if ok:results.append(run('official',[('paired',1.645)],MAIN))
    tab=pd.concat(results,ignore_index=True)
    save(tab,'表273_双路证据总分校准_冻结复核与消融')
    print(tab[tab.arm.isin(['primary',MAIN])].iloc[:,[0,1,4,5,6,7,8,9,10,11,12,13]].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):main()

