"""Adapter for the original, authorized analysis workspace. Never exports individual records."""
import os
import sys
from pathlib import Path
from collections import defaultdict
from unittest.mock import patch
import numpy as np

def collect(root):
    root=Path(root).resolve()
    os.environ["HF_HUB_OFFLINE"]="1"
    sys.path.insert(0,str(root/"workbench"))
    import edaic_midband_assessment as ma
    import edaic_paired_evidence_blocks as eb
    import edaic_block_retrospective as official
    import cmdc_legacy_pair_sensitivity as cm
    data={}
    with patch.object(ma,'FRESH',(31415,27182,16180,*range(11001,11008))):
        for k,tag in zip(('original','further','holdout','official'),(ma.A,ma.C,ma.B,ma.F)):
            y,z,seeds=ma.evaluate(tag)
            data[k+'_truth']=y.sum(1)
            for key,arm in zip(('initial','primary','adjusted'),('backbone','frozen','candidate')):
                data[k+'_'+key]=z[arm].sum(-1)
            print('S7/S8',k,len(y),seeds,flush=True)
    pid,y=eb.development()
    rows=defaultdict(list)
    for split,seed,i,tr,te in eb.partitions(pid):
        with np.load(eb.FOLDS/f"{split}_{seed}_{i}.npz",allow_pickle=False) as f:
            np.testing.assert_array_equal(te,f['te'])
            pairs=eb.exact_pairs(y[te].sum(1),f['prior_total'],pid[te]>=600,3.)
            if len(pairs):
                _,v=eb.compare(f,pairs,y[te])
                rows[str(seed) if split==ma.A else 'holdout'].append(v['local','matched'][:,2:4])
    for key,arr in rows.items():
        data['a_'+key]=np.concatenate(arr)
    # Stop at the summary boundary so the archived tables are never rewritten.
    class Collected(Exception):
        pass
    def take(store,expanded):
        data['a_official']=np.concatenate(store[ma.F,0,'same_true','local','matched'])[:,2:4]
        raise Collected
    with patch.object(official,'summarize',take):
        from threadpoolctl import threadpool_limits
        try:
            with threadpool_limits(limits=3):
                official.main()
        except Collected:
            pass
    print('S9A',[(k,len(v)) for k,v in data.items() if k.startswith('a_')],flush=True)
    for group in cm.cmdc([],False):
        pairs=next(x for rule,x in cm.pairings(group) if rule=='same_true')
        for method,name in [('source_only','source'),('unlabeled_other_group_centering','centered')]:
            df=cm.evaluate(group,pairs,method)
            np.testing.assert_allclose(df.gain,group.legacy_pairs[method][1],atol=1e-10)
            data[f'b_{name}_{len(df)}']=df[['own','wrong']].to_numpy()
    print('S9B',[(k,len(v)) for k,v in data.items() if k.startswith('b_')],flush=True)
    return data
