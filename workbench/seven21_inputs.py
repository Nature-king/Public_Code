"""Matched-budget bilingual retrieval, using existing local frozen models only.
New private inputs remain in workbench. Never write any transcripts or identifiers
to the aggregate tables. No questionnaire responses enter this routine.
"""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent
CACHE=W/'seven21_local'
SEVEN=np.array([0,1,3,4,5,6,7])
# Pairs describe one symptom in different words. None is extracted from a participant.
EN=[
("I no longer enjoy my usual activities.","I still enjoy my usual activities.",
 "Even the things I used to love feel like a chore.","I look forward to my hobbies and have fun doing them."),
("I feel sad or hopeless.","I am generally in good spirits and hopeful.",
 "I feel miserable and I cannot see things getting better.","I am in a pretty good mood and hopeful about the future."),
("I feel tired and have little energy.","I have plenty of energy.",
 "Ordinary chores leave me exhausted and I have to rest.","I have enough energy to get through my day."),
("I have lost my appetite or I eat too much.","My appetite and the amount I eat are normal.",
 "I skip meals because I am not hungry or keep eating when I am full.","I eat my regular meals and stop when I feel full."),
("I feel like a failure or blame myself.","I am at peace with myself and my efforts.",
 "I think I let my family down and keep blaming myself.","I am happy with what I have done and feel proud of myself."),
("I have trouble concentrating.","I can concentrate without difficulty.",
 "When I read or watch something, I keep losing track of it.","I can follow a whole book or movie without losing focus."),
("I move or talk unusually slowly or feel restless.","I move and speak at my normal pace and feel calm.",
 "People notice how slowly I move or that I cannot sit still.","I walk and talk at my usual pace and can sit still.")]
CN=[
("我对平常的活动失去了兴趣。","我还是很喜欢平常的活动。","以前最喜欢的事，现在做起来也觉得没意思。","我很期待做自己喜欢的事，做起来也很开心。"),
("我感到伤心或绝望。","我的心情不错，也有希望。","我很难过，觉得以后也不会好起来。","最近心情挺好，对将来也有信心。"),
("我容易疲倦，没有精力。","我精力充沛。","做一点家务就累得需要休息。","我有足够的力气做完一天的事情。"),
("我没胃口或吃得太多。","我的胃口和饭量都正常。","我没有食欲不想吃饭，或者吃饱了还不停地吃。","我按时吃饭，吃饱了就不吃了。"),
("我觉得自己很失败，责怪自己。","我对自己和付出的努力感到满意。","我觉得自己让家人失望了，一直怪自己。","我对自己做的事情满意，觉得挺自豪的。"),
("我很难集中注意力。","我可以集中注意力。","看书或看电视时我老是走神，跟不上内容。","看书或看电影我能一直专心，不会走神。"),
("我说话或动作变慢，或者总是坐立不安。","我的动作和语速都正常，坐得住。","别人发现我行动很慢，或者我总是动来动去坐不住。","我走路说话的速度和平常一样，也能安静坐着。")]
def choose(sim,original,offset):
    # sim has turn, item, assertion. Match both polarities with different turns.
    out=[]
    for i,(a,b) in enumerate(zip(offset[:-1],offset[1:])):
        raw=sim[a:b]
        relative=raw-raw.mean(1,keepdims=True)
        score=.5*(relative[:,:,2:]+relative[:,:,:2])
        rank=np.argsort(-score,axis=0,kind='stable')
        row=np.empty((7,6),int)
        for j in range(7):
            picked=[]
            for step in range(6):
                k=step%2
                turn=next(t for t in rank[:,j,k] if t not in picked)
                picked.append(turn)
            row[j]=np.array(picked)+a
        out.append(row)
    return np.stack([original,np.stack(out)],axis=1)

def build():
    import torch,gc,time,json
    from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
    from phq_cross_cohort_features import cmdc_segments,BGE,MODEL,encode_bge,contextual_premise,trim_shared
    import pandas as pd
    torch.set_num_threads(2)
    CACHE.mkdir(exist_ok=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    tokenizer=AutoTokenizer.from_pretrained(BGE,local_files_only=True)
    encoder=AutoModel.from_pretrained(BGE,local_files_only=True,dtype=dtype).eval().to(device)
    work=[]
    for name,queries in [('source',EN),('target',CN)]:
        with np.load(W/'person20_local'/(name+'.npz'),allow_pickle=False) as f:
            ids=f['ids'];off=f['offset'];vec=f['vectors'].astype(np.float32)
            old=f['slot'][:,SEVEN];position=f['positions'][:,SEVEN]
        if name=='source':
            texts=[]
            for pid in ids:
                table=pd.read_csv(Path('F:/dataset/AVEC2019-EDAIC/data')/f'{pid}_P'/f'{pid}_Transcript.csv',usecols=['Text'])
                texts.append([str(t).strip() for t in table.Text if str(t).strip()])
            groups=[[0]*len(r) for r in texts]
        else:texts,groups=cmdc_segments(ids)
        np.testing.assert_array_equal(np.diff(off),[len(s) for s in texts])
        embeddings=encode_bge([p for items in queries for p in items],tokenizer,encoder,device)
        sim=(vec@embeddings.T).reshape(len(vec),7,4)
        slots=choose(sim,old,off)
        pos=np.empty_like(slots)
        for i,(start,end) in enumerate(zip(off[:-1],off[1:])):
            j=slots[i]-start
            assert j.min()>=0 and j.max()<end-start
            pos[i]=j+3*np.asarray(groups[i])[j]
        np.testing.assert_array_equal(position,pos[:,0])
        assert (np.diff(np.sort(pos,axis=-1),axis=-1)>0).all()
        salience=sim[slots,np.arange(7)[None,None,:,None]]
        print(name,'rows',len(ids),'unique segments',len(np.unique(slots)),flush=True)
        work.append((name,queries,texts,groups,off,slots,pos,salience))
    del encoder
    gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    nli=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,use_safetensors=True,dtype=dtype).eval().to(device)
    label={v.lower():int(k) for k,v in nli.config.id2label.items()}
    cols=[label[c] for c in ['contradiction','entailment','neutral']]
    for name,queries,texts,groups,off,slots,pos,salience in work:
        path=CACHE/(name+'.npz')
        if path.exists():
            with np.load(path) as z:np.testing.assert_array_equal(z['slots'],slots)
            continue
        keys=np.unique(slots*7+np.arange(7)[None,None,:,None])
        lookup=np.searchsorted(keys,slots*7+np.arange(7)[None,None,:,None])
        length=max(len(tok.encode(v,add_special_tokens=False)) for q in queries for v in q[:2])
        budget=112-length-tok.num_special_tokens_to_add(pair=True)
        windows={}
        for idx in np.unique(keys//7):
            i=np.searchsorted(off,idx,side='right')-1
            s=texts[i];group=groups[i];t=idx-off[i]
            before=s[t-1] if t>0 and group[t-1]==group[t] else ''
            after=s[t+1] if t+1<len(s) and group[t+1]==group[t] else ''
            windows[idx]=trim_shared(tok,contextual_premise(tok,s[t],before,after,budget),budget)
        order=sorted(range(len(keys)),key=lambda i:len(windows[keys[i]//7]))
        probs=np.zeros((len(keys),2,3),np.float32)
        t0=time.monotonic()
        with torch.inference_mode():
            for j in range(0,len(keys),24):
                ix=order[j:j+24]
                x=[windows[keys[k]//7] for k in ix for s in range(2)]
                h=[queries[keys[k]%7][s] for k in ix for s in range(2)]
                batch=tok(x,h,padding=True,truncation='only_first',max_length=112,return_tensors='pt')
                assert batch['input_ids'].shape[1]<=112
                p=nli(**batch.to(device)).logits.float().softmax(-1)[:,cols]
                probs[ix]=p.cpu().numpy().reshape(-1,2,3)
                if j%4800==0:print(name,j,len(keys),round(time.monotonic()-t0,1),flush=True)
        np.testing.assert_allclose(probs.sum(-1),1,atol=1e-5)
        np.savez_compressed(path,slots=slots,positions=pos,probs=probs[lookup],salience=salience)
        print(name,'done',round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':build()
