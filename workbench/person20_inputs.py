"""Unlabelled, local BGE-M3 features. Reuse the exact stored top-six orders.
No transcript or participant identifier is written to any results table.
"""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
W=Path(__file__).resolve().parent
CACHE=W/'person20_local'
def prepare():
    import torch
    from transformers import AutoModel,AutoTokenizer
    from phq_cross_cohort_features import (BGE,CN_ANCHORS,CN_HYPOTHESES,CN_PARAPHRASES,cmdc_segments,encode_bge)
    from profile19_study import get_inputs
    from evidence import HYPOTHESES,POSITIVE,ABSENCE,ANCHORS
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok=AutoTokenizer.from_pretrained(BGE,local_files_only=True)
    model=AutoModel.from_pretrained(BGE,local_files_only=True,dtype=torch.float16 if device.type=='cuda' else torch.float32).eval().to(device)
    CACHE.mkdir(exist_ok=True)
    cn_no=['我依然对平常的活动感兴趣，能够感到乐趣。','我没有感到低落或绝望。','我睡得很正常，没有睡眠问题。',
            '我的精力和平时一样，并不疲倦。','我食欲正常，饮食习惯没有变化。','我对自己感觉不错，不觉得自己失败。',
            '我能够集中注意力，没有困难。','我动作速度正常，也能安静地坐着。']
    loc=W/'shared_phq_cross_cohort'
    with np.load(loc/'turn_slot_inputs.npz') as f:data={k:f[k] for k in f.files}
    for prefix,phrases in [('source',[ANCHORS,HYPOTHESES,POSITIVE,ABSENCE]),
                            ('target',[CN_ANCHORS,CN_HYPOTHESES,CN_PARAPHRASES,cn_no])]:
        pids=data[prefix+'_pids']
        anchor,pos1,pos2,no=[encode_bge(list(seq),tok,model,device).astype(float) for seq in phrases]
        if prefix=='source':
            with np.load(W/'ext_cache/edaic_utt_m3.npz') as f:
                np.testing.assert_array_equal(f['pids'],pids)
                off=f['off'];vectors=f['flat'].astype(np.float32)
            positions=[np.arange(j-i) for i,j in zip(off[:-1],off[1:])]
        else:
            texts,groups=cmdc_segments(pids)
            off=np.r_[0,np.cumsum(list(map(len,texts)))]
            positions=[np.arange(len(g))+3*np.array(g) for g in groups]
            vectors=encode_bge([s for v in texts for s in v],tok,model,device)
        sim=vectors@anchor.T
        pos=vectors@((pos1+pos2)*.5).T
        neg=vectors@no.T
        features=[]
        for i,(a,b) in enumerate(zip(off[:-1],off[1:])):
            ids=np.searchsorted(positions[i],data[prefix+'_positions'][i])
            np.testing.assert_array_equal(positions[i][ids],data[prefix+'_positions'][i])
            features.append(ids+a)
        stored=np.stack(features)
        top=np.stack([np.argsort(-sim[a:b],axis=0,kind='stable')[:6].T+a for a,b in zip(off[:-1],off[1:])])
        print(prefix,len(pids),vectors.shape,'match',np.mean(top==stored),'top1',np.mean(top[:,:,0]==stored[:,:,0]),flush=True)
        assert np.mean(top==stored)>.95
        np.savez(CACHE/(prefix+'.npz'),ids=pids,offset=off,slot=stored,sim=sim,pos=pos,neg=neg,
                 positions=data[prefix+'_positions'],direction=data[prefix+'_direction'],
                 vectors=vectors.astype(np.float16))
if __name__=='__main__':
    with threadpool_limits(limits=2):prepare()
