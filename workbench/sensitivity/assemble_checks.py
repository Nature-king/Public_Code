"""Run inside a trusted local research workspace after generating all inputs."""
from checks import summary
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
wb=root.parent

import pickle, pandas as pd
D=root;R=wb/'review24_local'
def load_d(tag):
 return pickle.loads((R/f'{tag}.bin').read_bytes())
reg={}
def group(name,y,base,f):
 a=dict(np.load(D/f'components_{f}.npz'))
 a.update(base=base,refined=a.pop('full'),truth=y)
 if name=='development':
  for k,v in np.load(D/'reselect.npz').items():a['nested_'+dict(one='single',two='pair',both='both')[k]]=v
  for k,v in np.load(D/'fresh_dev.npz').items():a['uniform_'+k]=v
  tmp=np.full_like(base,np.nan)
  for fo in d1.folds:
   c=np.load(D/('cal_%d_%d.npz'%([2024,42,7][fo.rep],fo.num%5)))
   np.testing.assert_array_equal(d1.pid[fo.row],c['pid']);np.testing.assert_array_equal(y[fo.row],c['y'])
   np.testing.assert_allclose(c['u'],c['q'].sum(1),atol=1e-8)
   tmp[fo.rep,fo.row]=c['q']
  a['calibrated']=tmp
 if name=='official':
  o=np.load(D/'cal_off.npz')
  u=np.load(D/'uniform_pred.npz')
  for d in [o,u]:np.testing.assert_array_equal(d['pid'],of['held_pid'])
  a.update(calibrated=o['q'][None],uniform_base=u['base'][None],uniform_refined=u['refined'][None])
  np.testing.assert_allclose(a['refined'][0],np.load(R/'prediction.npz')['model'],rtol=0,atol=1e-8)
 reg.update({name+'__'+k:v for k,v in a.items()})
d1=load_d('original');dh=load_d('interview')
of=np.load(wb/'edaic_midband_newfolds/cv_-1_0.npz')
group('development',d1.Y,d1.orig,'original')
group('holdout',dh.Y,dh.orig,'interview')
group('official',np.load(D/'cal_off.npz')['y'],of['q'][None],'official')
np.savez(D/'private_checks.npz',**reg)
summary(D/'private_checks.npz',D)
df=pd.read_csv(D/'metrics.csv');diff=pd.read_csv(D/'paired.csv')
print(df[df.model.isin(['calibrated','base','refined','nested_single','nested_pair','nested_both','uniform_base','uniform_refined','flat_role','no_encoder'])].iloc[:,:11].round(5).to_string(index=False))
print(diff.query("outcome=='item_MSE' and first in ['base','calibrated','uniform_base','no_encoder']").iloc[:,:7].round(5).to_string(index=False))
