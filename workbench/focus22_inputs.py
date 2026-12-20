"""Interview-only inputs. Reuse local frozen multilingual models. No transcripts exported."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from pathlib import Path
import numpy as np
import re
W=Path(__file__).resolve().parent
OUT=W/'focus22_local'
OUT.mkdir(exist_ok=True)
# The first three assertions serve as NLI hypotheses. The next three are behavioral retrieval prompts.
EN=[
['I have lost interest in things I used to enjoy.','I still enjoy my hobbies.','I have less time for my hobbies because I am busy.',
'I find my favorite activities less rewarding than before.','I look forward to the things I like to do.','My responsibilities leave very little free time.'],
['I feel physically tired and lack energy.','I have enough energy for my usual activities.','I have been having trouble sleeping at night.',
'I get exhausted by ordinary tasks and have to rest.','I feel energetic throughout my day.','I wake up a lot during the night.'],
['I have difficulty keeping my attention on what I am doing.','I am able to concentrate on what I am doing.','I cannot remember a specific detail from the past.',
'I lose track of what I am reading or watching and my mind wanders.','I can follow a story or conversation without getting distracted.','I forgot a name or a date from long ago.']]
ZH=[
['我对以前喜欢的事情失去了兴趣。','我现在仍然喜欢自己的爱好。','我忙得没时间做自己喜欢的事。',
'原来最喜欢的活动现在也觉得没意思。','我期待去做自己喜欢的事情。','事情很多，我没有空闲时间。'],
['我身体疲惫，觉得没有精力。','我有足够的精力做平常的事。','我晚上睡不好觉。',
'做点平常的事就筋疲力尽，得歇会儿。','我每天都精力充沛。','我夜里常常醒来。'],
['我做事很难集中注意力。','我做事时能够集中注意力。','我想不起以前的一件事的细节。',
'我看书或看电视时老是走神，跟不上内容。','我可以专心听人讲话，不会分心。','我忘记了以前的一个人名或日期。']]
def weight(t,cn):
    if cn:
        me='我' in t;question=bool(re.search('[?？]|你.*吗',t))
        past=bool(re.search('小时候|几年前|当时|上学时|那时候',t))
        recent=bool(re.search('现在|最近|每天|这段时间|目前|仍然',t))
    else:
        me=bool(re.search(r'\b(i|me|my|myself|mine)\b',t,re.I))
        question=('?' in t or bool(re.search(r"^(how|did|do|what|tell me|have you|why|when|are you|would you|can you)\b",t,re.I)))
        past=bool(re.search(r'\b(years ago|in school|as a kid|growing up|back then|as a child)\b',t,re.I))
        recent=bool(re.search(r'\b(now|lately|recently|still|anymore|these days|every day|currently)\b',t,re.I))
    return (.25 if question and not me else 1. if me else .7)*(.5 if past and not recent else 1.)
def build():
    import torch,pandas as pd,gc
    from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
    from phq_cross_cohort_features import BGE,MODEL,encode_bge,cmdc_segments
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    tok=AutoTokenizer.from_pretrained(BGE,local_files_only=True)
    net=AutoModel.from_pretrained(BGE,local_files_only=True,dtype=dtype).to(device).eval()
    queued=[]
    for side,probes in [('source',EN),('target',ZH)]:
        with np.load(W/'person20_local'/(side+'.npz')) as f:
            ids=f['ids'];off=f['offset'];v=f['vectors'].astype(np.float32)
        if side=='source':
            segments=[]
            for i in ids:
                df=pd.read_csv(Path('F:/dataset/AVEC2019-EDAIC/data')/f'{i}_P'/f'{i}_Transcript.csv',usecols=['Text'])
                segments.append([str(s).strip() for s in df.Text if str(s).strip()])
        else:segments,_=cmdc_segments(ids)
        np.testing.assert_array_equal(np.diff(off),list(map(len,segments)))
        txt=[s for ss in segments for s in ss]
        qual=np.array([weight(s,side=='target') for s in txt])
        emb=encode_bge([q for a in probes for q in a],tok,net,device)
        sim=(v@emb.T).reshape(len(v),3,6)
        mean=(sim[:,:,:3]+sim[:,:,3:])*.5
        slots=[]
        for a,b in zip(off[:-1],off[1:]):
            x=mean[a:b];ref=x.mean((1,2),keepdims=True)
            score=x[:,:,:2]-.5*(ref+x[:,:,2:])+.025*np.log(qual[a:b,None,None])
            ranks=np.argsort(-score,axis=0,kind='stable')
            arr=[]
            for k in range(3):
                take=[]
                for j in range(6):
                    take.append(next(i for i in ranks[:,k,j%2] if i not in take))
                arr.append(np.array(take)+a)
            slots.append(arr)
        slots=np.asarray(slots)
        assert (slots>=off[:-1,None,None]).all() and (slots<off[1:,None,None]).all()
        queued.append((side,probes,ids,txt,qual,sim,slots))
    del net;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    net=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,use_safetensors=True,dtype=dtype).to(device).eval()
    labs={v.lower():int(k) for k,v in net.config.id2label.items()}
    order=[labs[k] for k in ('contradiction','entailment','neutral')]
    for side,probes,ids,txt,qual,sim,slots in queued:
        unique=np.unique(slots)
        path=OUT/(side+'.npz')
        hy=[p for tri in probes for p in tri[:3]]
        out=np.zeros((len(unique)*9,3),np.float32)
        perm=np.argsort([len(txt[idx]) for idx in unique],kind='stable')
        batch=(perm[:,None]*9+np.arange(9)).ravel()
        with torch.inference_mode():
            for i in range(0,len(batch),48):
                ix=batch[i:i+48]
                raw=[txt[unique[k//9]] for k in ix]
                query=[hy[k%9] for k in ix]
                enc=tok(raw,query,padding=True,max_length=128,truncation='only_first',return_tensors='pt')
                assert enc['input_ids'].shape[1]<=128
                out[ix]=net(**enc.to(device)).logits.float().softmax(-1)[:,order].cpu().numpy()
        np.testing.assert_allclose(out.sum(1),1.,atol=1.e-5)
        np.savez_compressed(path,ids=ids,qual=qual,sim=sim,slots=slots,unique=unique,probs=out.reshape(-1,3,3,3))
        print(side,len(ids),len(unique),len(batch),flush=True)
if __name__=='__main__':build()

