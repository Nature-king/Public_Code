"""Label-blind bilingual evidence. Raw answers stay in memory; one recording per CMDC question.
Four probes separate anticipation from enjoyment and energy from exertion and sleep."""
from affect23 import C,W,D,groups,cn_folder
from focus22_inputs import weight
import numpy as np,pandas as pd,re,sys,os,gc
EN=[
['I am no longer motivated to do things I used to like.','I want to take part in my regular hobbies.',
 'The activities I like give me very little pleasure now.','I still get pleasure from doing the things I like.',
 'I would enjoy my usual activities if I had time.','I am talking about hobbies, fun or leisure activities.'],
['I lack energy during the day.','I have enough energy during the day.',
 'Normal tasks wear me out and I have to take a break.','I can finish my usual activities without getting tired.',
 'I have trouble getting enough sleep at night.','I am describing how tired or energetic I feel during daily activities.'],
['I find it hard to keep my mind on one thing.','I can keep my attention on a task.',
 'I often lose track when reading or following a conversation.','I can keep up when reading or following a conversation.',
 'I forgot a detail from the distant past.','I am discussing the ability to focus on reading or work.']]
ZH=[
['我现在对以前喜欢做的事情提不起兴趣。','我还想去参加自己喜欢的活动。',
 '我现在做喜欢的事也很难感到快乐。','做喜欢的事依然能给我带来快乐。',
 '如果有时间，我还是会喜欢原来的活动。','我在谈论兴趣爱好、娱乐或者休闲活动。'],
['我白天经常觉得精力不足。','我白天的精力很充足。',
 '平常的事情做一会儿就累得需要休息。','我能做完平常的事情而不觉得累。',
 '我晚上睡不好。','我在说自己日常活动时是否感到疲劳或精力充沛。'],
['我做事情的时候难以把注意力集中在一件事上。','做事的时候我能保持专注。',
 '我看书或者听别人说话时经常走神。','我看书或跟别人说话时能跟上思路。',
 '我忘记了很久以前的一件小事。','我在说看书或者工作时的专注程度。']]
def texts(side,ids):
    for i in ids:
        if side=='source':
            df=pd.read_csv(D/'AVEC2019-EDAIC/data'/f'{i}_P'/f'{i}_Transcript.csv',usecols=['Text'])
            yield [str(t).strip() for t in df.Text if str(t).strip()]
        else:yield [p.read_text(encoding='utf-8-sig').strip() for p in sorted(cn_folder(i).glob('Q*.txt'))]
def quality(s,cn):
    length=len(s) if cn else len(s.split())
    q=weight(s,cn)
    if not cn:
        prompt=bool(re.search(r"^(how (are|do|did|would|often|long)|do you|can you|have you|tell me|what (do|is|was|did|are)|when (do|did|is)|why (are|do|did)|where (do|did|are)|are you|could you|describe your)\b",s,re.I))
        if prompt:q*=.1
    return q*max(.03,min(length/(9 if cn else 6),1.))
def prepare(net,tok,device,side):
    fn=C/f'{side}_words.npz';ids=groups(side)
    sentences=list(texts(side,ids));txt=sum(sentences,[]);off=np.r_[0,np.cumsum(list(map(len,sentences)))]
    if fn.exists():
        with np.load(fn) as h:
            np.testing.assert_array_equal(off,h['off'])
            np.testing.assert_array_equal(ids,h['ids'])
            return txt,h['sel']
    import torch
    def encode(raw,budget):
        indexes=np.argsort(list(map(len,raw)),kind='stable')
        out=np.empty((len(indexes),1024),np.float32)
        with torch.inference_mode():
            for start in range(0,len(indexes),22):
                take=indexes[start:start+22]
                item=tok([raw[j] for j in take],truncation=True,max_length=budget,padding=True,return_tensors='pt')
                h=net(**item.to(device)).last_hidden_state[:,0].float()
                out[take]=torch.nn.functional.normalize(h,dim=1).cpu().numpy()
        return out
    if side=='source':
        with np.load(W/'person20_local/source.npz') as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['offset'],off)
            v=f['vectors'].astype(np.float32)
        v=v/np.maximum(1e-7,np.linalg.norm(v,axis=1,keepdims=True))
    else:v=encode(txt,192)
    h=encode([s for language in (EN,ZH) for row in language for s in row],64)
    sim=(v@h.T).reshape(len(txt),2,3,6)
    cn=side=='target';qual=np.array([quality(s,cn) for s in txt])
    hits=[]
    for a,b in zip(off[:-1],off[1:]):
        # Language-specific and bilingual retrieval with fixed directions and a topical foil.
        scores=(.5*sim[a:b,int(cn)]+.5*sim[a:b].mean(1))
        common=scores.mean((1,2),keepdims=True)
        rank=scores[:,:,:4]-.5*common-.35*scores[:,:,4:5]+.35*scores[:,:,5:6]+.04*np.log(qual[a:b,None,None])
        index=np.argsort(-rank,axis=0,kind='stable')
        def select(k):
            ret=[]
            for j in [0,1,2,3,0,1]:
                chosen=next(i for i in index[:,k,j] if i not in ret)
                ret.append(chosen)
            return np.array(ret)+a
        hits.append(np.stack([select(k) for k in range(3)]))
    slots=np.stack(hits)
    assert np.all(slots>=off[:-1,None,None]) and np.all(slots<off[1:,None,None])
    assert np.isfinite(sim).all() and np.isfinite(v).all()
    np.savez_compressed(fn,ids=ids,off=off,emb=v.astype(np.float16),sim=sim,sel=slots,qual=qual,lens=np.array([len(t) if cn else len(t.split()) for t in txt]))
    return txt,slots
def main():
    from phq_cross_cohort_features import MODEL,BGE
    import torch
    from transformers import AutoModel,AutoModelForSequenceClassification,AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()
    torch.set_num_threads(2);device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    todo=[s for s in ['source','target'] if not (C/f'{s}_meaning.npz').is_file()]
    if not todo:return
    need=any(not (C/f'{s}_words.npz').exists() for s in todo)
    tok=AutoTokenizer.from_pretrained(BGE,local_files_only=True) if need else None
    net=AutoModel.from_pretrained(BGE,local_files_only=True,dtype=dtype).to(device).eval() if need else None
    data={s:prepare(net,tok,device,s) for s in todo}
    del tok,net;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    net=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,use_safetensors=True,dtype=dtype).to(device).eval()
    labs={v.lower():int(k) for k,v in net.config.id2label.items()};order=[labs[k] for k in ('contradiction','entailment','neutral')]
    for s in todo:
        txt,slot=data[s]
        ix,jx=np.unique(np.column_stack((slot.ravel(),np.broadcast_to(np.arange(3)[None,:,None],slot.shape).ravel())),axis=0,return_inverse=True)
        p=np.empty((len(ix),5,3),np.float32)
        h=ZH if s=='target' else EN
        seq=np.argsort([len(txt[i]) for i,j in ix],kind='stable')
        with torch.inference_mode():
            for a in range(0,len(seq),7):
                inds=seq[a:a+7]
                raw=[txt[i] for i,j in ix[inds] for _ in range(5)]
                hyp=[z for i,j in ix[inds] for z in h[j][:5]]
                batch=tok(raw,hyp,padding=True,max_length=160,truncation='only_first',return_tensors='pt')
                p[inds]=net(**batch.to(device)).logits.float().softmax(-1)[:,order].cpu().numpy().reshape(-1,5,3)
                if a%700==0:print(s,a,'/',len(seq),flush=True)
        np.testing.assert_allclose(p.sum(-1),1.,atol=1e-5)
        np.savez_compressed(C/f'{s}_meaning.npz',slots=slot,prob=p[jx.reshape(slot.shape)])
if __name__=='__main__':main()

