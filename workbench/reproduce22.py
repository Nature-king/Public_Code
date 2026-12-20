"""Run in the local private environment with the previous experiment 21 caches present.
Default validates aggregate tables. --rerun rebuilds this round; no network requests.
"""
from pathlib import Path
import os,sys,subprocess
import pandas as pd
import numpy as np
W=Path(__file__).resolve().parent
P=W.parent/'paper'/'图'/'CMPB定稿'
T=P/'表'/'探索性分析';F=P/'图'/'探索性分析'
D=W/'focus22_local';OLD=W/'seven21_local'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUTF8='1')
def run(task):
    subprocess.run([sys.executable,'-X','utf8',*task.split()],cwd=W,check=True)
def replay():
    if not all((D/(k+'.npz')).is_file() for k in ['source','target']):run('focus22_inputs.py')
    for task in ['safe22.py','focus22_study.py','behavior22.py','focus22_fixed.py original extra interview',
        'ordinal22.py','ordinal22_robust.py','score22_lock.py original extra interview','focus22_nested.py',
        'score22_lock.py official','focus22_fixed.py official','focus22_results.py','cn22_audio.py',
        'cn22_transfer.py','score22_nested.py','focus22_audit.py','focus22_mechanism.py','focus22_figures.py']:
        run(task)
def verify():
    def file(i):
        x=list(T.glob(f'表{i}_*.csv'))
        assert len(x)==1
        a=pd.read_csv(x[0])
        assert len(a)>0 and not {'pid','id','patient_id','participant','transcript','text'}.intersection(c.lower() for c in a.columns)
        return a
    def eq(a,b):np.testing.assert_allclose(a,b,atol=2.e-8,rtol=0.)
    def ccc(y,p):
        cov=(p*y).mean(1)-p.mean(1)*y.mean()
        return np.mean((2*cov)/(p.var(1)+y.var()+(p.mean(1)-y.mean())**2))
    for i in range(292,318):file(i)
    for x in [28,29]:
        for ext in ['png','svg','pdf']:
            a=list(F.glob(f'图{x}_*.'+ext));assert len(a)==1 and a[0].stat().st_size>5000
    count=0
    for phase,rows,reps in [('original',218,3),('extra',218,10),('interview',30,1),('official',56,1)]:
        with np.load(D/f'locked_{phase}.npz') as z,np.load(D/f'score_{phase}.npz') as v,np.load(OLD/f'res_{phase}.npz') as orig:
            assert z['assigned'].shape==(reps,rows,8)
            t=v['truth'];u=v['primary'];p=v['paired_agree_reliable']
            y=orig['labels'];eq(t,y.sum(1))
            eq(u,z['template'].sum(2))
            h=z['assigned'];m=z['template']
            eq(h.sum(2),u);eq(h[:,:,2],m[:,:,2]);idx=[0,3,6]
            eq(h[:,:,idx].sum(2),m[:,:,idx].sum(2))
            eq(h[:,:,[1,4,5,7]].sum(2),m[:,:,[1,4,5,7]].sum(2))
            assert h.min()>-1.e-8 and h.max()<3+1e-8
            assert (p>=np.minimum(u,14)-1.e-9).all() and (p<=np.maximum(u,10)+1.e-9).all()
            assert abs(p-u).max()<=1+1.e-8
            for a in np.linspace(10,14,81):assert (abs(p-a)<=abs(u-a)+1e-8).all()
            mask=(t>=10)&(t<=14)
            if phase=='official':
                assert int(mask.sum())==9;eq(u[:,mask],p[:,mask])
            a=file(303).query('stage==@phase and arm=="paired_agree_reliable"').iloc[0]
            eq([abs(t-p).mean(),ccc(t,p),abs(t-p)[:,mask].mean()],[a.MAE,a.CCC,a['10–14']])
            for j in idx:
                item=j+1
                row=file(301).query('stage==@phase and ref=="template" and item==@item').iloc[0]
                eq(np.mean((m[:,:,j]-y[:,j])**2-(h[:,:,j]-y[:,j])**2),row.gain)
            count+=p.size
    assert file(304).query('band=="10–14"').worse.sum()==0
    assert file(311).middle_worse.sum()==0
    assert len(list((D/'cmdc').glob('*.npz')))==76
    for path in (D/'cmdc').glob('*.npz'):
        with np.load(path) as arr:
            assert arr['win'].shape==(8,23) and np.isfinite(arr['win']).all()
    # Recompute one stored development recording to verify the channel selection and window order.
    with np.load(W/'ext_cache'/'edaic_win_av.npz') as f:
        i=np.flatnonzero(f['split']!='test')[0];pid=f['pids'][i]
        path=Path('F:/dataset/AVEC2019-EDAIC/data')/f'{pid}_P'/'features'/f'{pid}_OpenSMILE2.3.0_egemaps.csv'
        xx=pd.read_csv(path,sep=';').drop(columns=['name','frameTime']).to_numpy(np.float32)
        xx=xx[np.isfinite(xx).any(1)];b=np.linspace(0,len(xx),9).astype(int)
        frame=np.stack([np.nanmean(xx[l:r],0) for l,r in zip(b[:-1],b[1:])])
        np.testing.assert_allclose(f['winA'][i],frame,rtol=1.e-6,atol=1.e-6)
    print('Validated 26 tables, 6 figure files,',count,'E-DAIC score pairs (repeats included), 76 CMDC audio caches and three fixed-sum constraints.')
if __name__=='__main__':
    if '--rerun' in sys.argv:replay()
    verify()
    if '--rerun' in sys.argv or '--report' in sys.argv:run('focus22_report.py')

